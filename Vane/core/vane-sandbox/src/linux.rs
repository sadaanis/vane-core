//! Native Linux two-process Supervisor/Worker kernel lockdown:
//! - Ring 2: Sealed anonymous `memfd_create` AOT `.cwasm` + `AF_UNIX` `socketpair` IPC + `PR_SET_PDEATHSIG(SIGKILL)`.
//! - Ring 3: `landlock 0.4.8` empty default-deny ruleset (`BestEffort` across Linux 5.13–7.3+).
//! - Ring 4: `RLIMIT_CORE=0`, `RLIMIT_NPROC=0`, `RLIMIT_NOFILE=16` + `seccompiler 0.5.0` BPF allowlist (`TSYNC`).

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command};

use landlock::{
    ABI, Access, AccessFs, AccessNet, CompatLevel, Compatible, RestrictSelfAttr, Ruleset,
    RulesetAttr, RulesetStatus, Scope,
};
use seccompiler::{BpfProgram, SeccompAction, SeccompFilter, TargetArch};
use vane_protocol::IpcMessageType;

use crate::ipc_channel::FramedIpcStream;
#[cfg(feature = "red-team-probes")]
use crate::protocol::{EscapeProbeKind, EscapeProbeResult};
use crate::protocol::{
    JailReport, LoadRollbackReq, SaveRollbackReq, SaveRollbackResp, StepTickReq, StepTickResp,
    WorkerInitReq, WorkerReadyResp,
};
#[cfg(feature = "red-team-probes")]
use crate::worker_runner::PROBE_FRAME_FLAG;
use crate::{SandboxError, WORKER_MODE_FLAG};

/// CLI flag carrying the inherited IPC `socketpair` file descriptor number.
pub const LINUX_IPC_FD_FLAG: &str = "--ipc-fd";

/// CLI flag carrying the inherited sealed `memfd` `.cwasm` file descriptor number.
pub const LINUX_CWASM_FD_FLAG: &str = "--cwasm-fd";

/// Supervisor-side handle to a native Linux jailed Worker child process.
pub struct LinuxWorkerHandle {
    child: Child,
    ipc: FramedIpcStream<UnixStream>,
}

impl LinuxWorkerHandle {
    /// Spawns `worker_executable` in locked-down Linux Worker mode and completes the initial handshake.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if `memfd_create`, `socketpair`, `spawn`, or Worker lockdown fails.
    pub fn spawn(
        worker_executable: &Path,
        cwasm_bytes: &[u8],
        init_req: &WorkerInitReq,
    ) -> Result<(Self, JailReport), SandboxError> {
        let memfd = create_sealed_cwasm_memfd(cwasm_bytes)?;
        let (parent_sock, child_sock) = UnixStream::pair()
            .map_err(|err| SandboxError::Os(format!("socketpair failed: {err}")))?;

        let child_ipc_fd = child_sock.as_raw_fd();
        let child_cwasm_fd = memfd.as_raw_fd();

        let mut cmd = Command::new(worker_executable);
        cmd.arg(WORKER_MODE_FLAG)
            .arg(LINUX_IPC_FD_FLAG)
            .arg(child_ipc_fd.to_string())
            .arg(LINUX_CWASM_FD_FLAG)
            .arg(child_cwasm_fd.to_string())
            .env_clear();

        // SAFETY: `pre_exec` runs in the forked child prior to `execve` and invokes only
        // async-signal-safe syscalls (`prctl`, `fcntl`, `close`).
        unsafe {
            cmd.pre_exec(move || {
                // Immediately kill Worker with SIGKILL if Supervisor exits or crashes.
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Clear FD_CLOEXEC ONLY on the two sanctioned handoff FDs.
                clear_cloexec(child_ipc_fd)?;
                clear_cloexec(child_cwasm_fd)?;
                // Close any extraneous inherited file descriptors >= 3 except the 2 handoff FDs.
                close_extraneous_fds(child_ipc_fd, child_cwasm_fd);
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|err| SandboxError::Os(format!("failed to spawn linux worker: {err}")))?;

        // Close parent copies of the child's descriptors immediately after spawn.
        drop(child_sock);
        drop(memfd);

        let mut ipc = FramedIpcStream::new(parent_sock);
        ipc.send_cbor(IpcMessageType::InitWorld, 0, init_req)?;

        let ready: WorkerReadyResp = match ipc.recv_cbor(IpcMessageType::WorkerReady) {
            Ok(r) => r,
            Err(err) => {
                drop(ipc);
                std::thread::sleep(std::time::Duration::from_millis(20));
                let status = child.try_wait().ok().flatten().or_else(|| {
                    let _ = child.kill();
                    child.wait().ok()
                });
                return Err(SandboxError::WorkerTerminated(format!(
                    "worker failed before ready (status={status:?}): {err}"
                )));
            }
        };

        Ok((Self { child, ipc }, ready.jail))
    }

    /// Returns the Worker's OS PID.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Executes one deterministic tick inside the jailed Linux Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if IPC fails or the Worker terminated.
    pub fn step_tick(&mut self, req: &StepTickReq) -> Result<StepTickResp, SandboxError> {
        self.ipc.send_cbor(IpcMessageType::StepTick, 0, req)?;
        self.ipc.recv_cbor(IpcMessageType::TickResult)
    }

    /// Captures capped rollback state from the jailed Linux Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if IPC fails or the Worker terminated.
    pub fn save_rollback_state(
        &mut self,
        req: &SaveRollbackReq,
    ) -> Result<SaveRollbackResp, SandboxError> {
        self.ipc.send_cbor(IpcMessageType::SaveRollback, 0, req)?;
        self.ipc.recv_cbor(IpcMessageType::SaveRollback)
    }

    /// Restores rollback state inside the jailed Linux Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if IPC fails or guest rollback restore fails.
    pub fn load_rollback_state(&mut self, req: &LoadRollbackReq) -> Result<(), SandboxError> {
        self.ipc.send_cbor(IpcMessageType::LoadRollback, 0, req)?;
        let resp: StepTickResp = self.ipc.recv_cbor(IpcMessageType::LoadRollback)?;
        if resp.ok {
            Ok(())
        } else {
            Err(SandboxError::WorkerTerminated(
                resp.error
                    .unwrap_or_else(|| "load_rollback failed".to_owned()),
            ))
        }
    }

    /// Dispatches a red-team escape probe into the jailed Linux Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError::Ipc`] when seccomp kills the Worker with `SIGSYS` on forbidden syscall.
    #[cfg(feature = "red-team-probes")]
    pub fn run_escape_probe(
        &mut self,
        probe: &EscapeProbeKind,
    ) -> Result<EscapeProbeResult, SandboxError> {
        self.ipc
            .send_cbor(IpcMessageType::StorageRpc, PROBE_FRAME_FLAG, probe)?;
        self.ipc.recv_cbor(IpcMessageType::StorageRpc)
    }

    /// Sends clean shutdown, kills if unresponsive, and reaps the Worker process.
    pub fn shutdown(&mut self) {
        let _ = self.ipc.send_cbor(IpcMessageType::Shutdown, 0, &());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LinuxWorkerHandle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Worker-side entrypoint invoked when a native Linux executable is started with `--vane-worker`.
///
/// Reads the sealed `.cwasm` from `--cwasm-fd`, closes it immediately, runs Wasmtime setup,
/// applies Landlock + `RLIMIT_*` + `seccompiler` BPF `TSYNC`, and serves ticks over `--ipc-fd`.
///
/// # Errors
/// Returns [`SandboxError`] if CLI flags are missing, descriptors are invalid, or lockdown fails.
pub fn run_linux_worker_from_args(args: &[String]) -> Result<(), SandboxError> {
    let ipc_fd = parse_fd_arg(args, LINUX_IPC_FD_FLAG)?;
    let cwasm_fd = parse_fd_arg(args, LINUX_CWASM_FD_FLAG)?;

    // SAFETY: `cwasm_fd` was inherited strictly from the trusted Supervisor's sealed `memfd`.
    let mut cwasm_file = unsafe { File::from_raw_fd(cwasm_fd) };
    let mut cwasm_bytes = Vec::new();
    cwasm_file
        .read_to_end(&mut cwasm_bytes)
        .map_err(|err| SandboxError::Os(format!("failed reading sealed cwasm memfd: {err}")))?;
    drop(cwasm_file);

    // SAFETY: `ipc_fd` was inherited strictly from the Supervisor's anonymous `socketpair`.
    // Using `File::from_raw_fd` guarantees pure `SYS_read`/`SYS_write` (zero `sendto`/`recvfrom`
    // socket syscalls required in the seccomp BPF allowlist).
    let ipc_stream = unsafe { File::from_raw_fd(ipc_fd) };

    // SAFETY: `cwasm_bytes` were transferred over a sealed anonymous memfd from the local Supervisor.
    unsafe {
        crate::worker_runner::run_jailed_worker_loop(ipc_stream, &cwasm_bytes, apply_linux_jail)
    }
}

/// Applies Ring 3 (`landlock 0.4.8` empty default-deny ruleset) + Ring 4 (`RLIMIT_*` +
/// `seccompiler 0.5.0` BPF allowlist applied atomically with `TSYNC`) to the current Worker.
///
/// # Errors
/// Returns [`SandboxError::Os`] if Landlock, rlimits, or seccomp installation fails.
pub fn apply_linux_jail() -> Result<JailReport, SandboxError> {
    // 1. Ring 3: Landlock empty default-deny ruleset (FS + ResolveUnix + TCP + scoped UNIX/signals)
    // applied atomically across all threads (`all_threads(true)` ABI v8+) with `BestEffort` across
    // Linux 5.13 through 7.3+ (ABI v10).
    let abi = ABI::V10;
    let status = Ruleset::default()
        .set_compatibility(CompatLevel::BestEffort)
        .handle_access(AccessFs::from_all(abi))
        .map_err(|err| SandboxError::Os(format!("landlock fs access setup failed: {err}")))?
        .handle_access(AccessNet::from_all(abi))
        .map_err(|err| SandboxError::Os(format!("landlock net access setup failed: {err}")))?
        .scope(Scope::from_all(abi))
        .map_err(|err| SandboxError::Os(format!("landlock scope setup failed: {err}")))?
        .create()
        .map_err(|err| SandboxError::Os(format!("landlock ruleset create failed: {err}")))?
        .all_threads(true)
        .map_err(|err| SandboxError::Os(format!("landlock all_threads setup failed: {err}")))?
        .restrict_self()
        .map_err(|err| SandboxError::Os(format!("landlock restrict_self failed: {err}")))?;

    let landlock_ok = !matches!(status.ruleset, RulesetStatus::NotEnforced);

    // 2. Ring 4a: Hard process resource limits (zero core dumps, zero new threads/procs, <= 16 FDs).
    apply_rlimit(libc::RLIMIT_CORE, 0)?;
    apply_rlimit(libc::RLIMIT_NPROC, 0)?;
    apply_rlimit(libc::RLIMIT_NOFILE, 16)?;

    // 3. Ring 4b: Pure-Rust seccomp-bpf allowlist applied atomically across all threads (`TSYNC`).
    let bpf = build_worker_seccomp_bpf()?;
    seccompiler::apply_filter_all_threads(&bpf)
        .map_err(|err| SandboxError::Os(format!("seccomp TSYNC apply failed: {err}")))?;

    Ok(JailReport {
        platform: "linux".to_owned(),
        fs_net_jail_active: landlock_ok,
        syscall_or_job_jail_active: true,
        rlimits_active: true,
        detail: format!(
            "Landlock {:?} + RLIMIT(NPROC=0,NOFILE=16,CORE=0) + Seccomp BPF TSYNC (KILL_PROCESS)",
            status.ruleset
        ),
    })
}

fn build_worker_seccomp_bpf() -> Result<BpfProgram, SandboxError> {
    let arch = current_seccomp_arch()?;
    let mut rules: BTreeMap<i64, Vec<seccompiler::SeccompRule>> = BTreeMap::new();

    // Minimal pure-compute post-init allowlist (openat, socket, connect, execve, clone, fork,
    // ptrace, prctl are strictly excluded and trigger instant SECCOMP_RET_KILL_PROCESS).
    // Includes `SYS_restart_syscall` (kernel auto-restart of `clock_nanosleep` in the 1 ms epoch
    // ticker thread), `SYS_rt_sigprocmask` (Wasmtime trap unwinding), and `SYS_getrandom` (pure
    // CSPRNG bytes for Rust stdlib hashers with zero FS/net/proc escape surface).
    let allowed: &[i64] = &[
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_close,
        libc::SYS_mmap,
        libc::SYS_munmap,
        libc::SYS_mprotect,
        libc::SYS_brk,
        libc::SYS_futex,
        libc::SYS_clock_gettime,
        libc::SYS_clock_nanosleep,
        libc::SYS_nanosleep,
        libc::SYS_restart_syscall,
        libc::SYS_rt_sigprocmask,
        libc::SYS_rt_sigreturn,
        libc::SYS_sigaltstack,
        libc::SYS_getrandom,
        libc::SYS_exit,
        libc::SYS_exit_group,
        libc::SYS_sched_yield,
        libc::SYS_madvise,
    ];

    for &syscall in allowed {
        rules.insert(syscall, Vec::new());
    }

    let filter = SeccompFilter::new(
        rules,
        SeccompAction::KillProcess,
        SeccompAction::Allow,
        arch,
    )
    .map_err(|err| SandboxError::Os(format!("seccomp filter build failed: {err}")))?;

    filter
        .try_into()
        .map_err(|err| SandboxError::Os(format!("seccomp BPF compile failed: {err}")))
}

#[allow(clippy::unnecessary_wraps)]
fn current_seccomp_arch() -> Result<TargetArch, SandboxError> {
    #[cfg(target_arch = "x86_64")]
    {
        Ok(TargetArch::x86_64)
    }
    #[cfg(target_arch = "aarch64")]
    {
        Ok(TargetArch::aarch64)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        Err(SandboxError::Os(
            "unsupported Linux CPU architecture for seccompiler".to_owned(),
        ))
    }
}

fn create_sealed_cwasm_memfd(cwasm_bytes: &[u8]) -> Result<OwnedFd, SandboxError> {
    let name = CString::new("vane-cwasm").expect("static name has no interior NUL");
    // SAFETY: `memfd_create` creates a fresh anonymous memory-backed file descriptor owned by us.
    let raw_fd = unsafe { libc::memfd_create(name.as_ptr(), libc::MFD_ALLOW_SEALING) };
    if raw_fd < 0 {
        return Err(SandboxError::Os(format!(
            "memfd_create failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    // SAFETY: `raw_fd` is a newly created valid file descriptor.
    let mut file = unsafe { File::from_raw_fd(raw_fd) };
    file.write_all(cwasm_bytes)
        .map_err(|err| SandboxError::Os(format!("memfd write failed: {err}")))?;
    file.seek(SeekFrom::Start(0))
        .map_err(|err| SandboxError::Os(format!("memfd seek failed: {err}")))?;

    let seals = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    // SAFETY: `file.as_raw_fd()` is a valid `MFD_ALLOW_SEALING` memfd.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } != 0 {
        return Err(SandboxError::Os(format!(
            "memfd F_ADD_SEALS failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    Ok(OwnedFd::from(file))
}

fn apply_rlimit(
    resource: libc::__rlimit_resource_t,
    limit: libc::rlim_t,
) -> Result<(), SandboxError> {
    let rlim = libc::rlimit {
        rlim_cur: limit,
        rlim_max: limit,
    };
    // SAFETY: Valid `rlimit` struct passed to POSIX `setrlimit`.
    if unsafe { libc::setrlimit(resource, &raw const rlim) } != 0 {
        return Err(SandboxError::Os(format!(
            "setrlimit({resource}) failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

fn clear_cloexec(fd: RawFd) -> std::io::Result<()> {
    // SAFETY: `fd` is a valid inherited file descriptor owned by the child process.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: Clears only `FD_CLOEXEC` on `fd`.
    if unsafe { libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

fn close_extraneous_fds(keep_a: RawFd, keep_b: RawFd) {
    // Close all descriptors >= 3 up to 1024 except the two sanctioned handoff descriptors.
    // (Using a fixed upper bound avoids allocating or reading `/proc/self/fd` inside `pre_exec`.)
    for fd in 3..1024 {
        if fd != keep_a && fd != keep_b {
            // SAFETY: Best-effort close of inherited descriptors in forked child before `execve`.
            unsafe {
                let _ = libc::close(fd);
            }
        }
    }
}

fn parse_fd_arg(args: &[String], flag: &str) -> Result<RawFd, SandboxError> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .ok_or_else(|| SandboxError::Os(format!("missing required worker flag {flag}")))?
        .get(1)
        .ok_or_else(|| SandboxError::Os(format!("missing value for {flag}")))?
        .parse::<RawFd>()
        .map_err(|err| SandboxError::Os(format!("invalid fd for {flag}: {err}")))
}
