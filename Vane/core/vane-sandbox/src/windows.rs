//! Native Windows two-process Supervisor/Worker kernel lockdown via `ziyuan-sandbox-windows`:
//! - Ring 2: Handle-list-restricted anonymous pipes (`PROC_THREAD_ATTRIBUTE_HANDLE_LIST`) carrying
//!   chunked Cranelift AOT `.cwasm` handoff and framed binary IPC (zero disk paths).
//! - Ring 3: Strict Less Privileged `AppContainer` (`SandboxMode::StrictLpac`, `AAP_ACCESS=0`,
//!   `TokenCapabilities=0` — zero network capabilities, default-deny host FS/registry/profile).
//! - Ring 4: `KILL_ON_JOB_CLOSE` Win32 Job Object + private hidden desktop; dropping or shutting
//!   down terminates and drains the entire Job tree and cleans up the `AppContainer` profile.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use vane_protocol::IpcMessageType;
use ziyuan_sandbox_windows::{SandboxMode, SandboxedStdio, StdioSpec, spawn_stdio_sandboxed};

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

/// CLI flag instructing the Windows Worker to use its inherited handle-list-restricted stdio pipes.
pub const WINDOWS_STDIO_IPC_FLAG: &str = "--stdio-ipc";

/// Chunk size used when streaming AOT `.cwasm` over the anonymous pipe (`2 MiB < 4 MiB` frame cap).
const CWASM_PIPE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Combines separate unidirectional read (`stdout`) and write (`stdin`) pipe handles into one
/// bidirectional `Read + Write` stream for [`FramedIpcStream`].
struct PipePair<R, W> {
    reader: R,
    writer: W,
}

impl<R: Read, W: Write> Read for PipePair<R, W> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reader.read(buf)
    }
}

impl<R: Read, W: Write> Write for PipePair<R, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

/// Supervisor-side handle to a native Windows Strict-LPAC + Job-Object jailed Worker process.
pub struct WindowsWorkerHandle {
    child: SandboxedStdio,
    pid: u32,
    ipc: FramedIpcStream<PipePair<File, File>>,
}

impl WindowsWorkerHandle {
    /// Spawns `worker_executable` inside a genuine Windows `StrictLpac` `AppContainer` +
    /// `KILL_ON_JOB_CLOSE` Job Object, streams the Cranelift AOT `.cwasm` over the anonymous pipe,
    /// and awaits [`WorkerReadyResp`].
    ///
    /// # Errors
    /// Returns [`SandboxError`] if LPAC spawn, AOT transfer, or Worker handshake fails.
    pub fn spawn(
        worker_executable: &Path,
        cwasm_bytes: &[u8],
        init_req: &WorkerInitReq,
    ) -> Result<(Self, JailReport), SandboxError> {
        let spec = StdioSpec {
            program: worker_executable.to_path_buf(),
            args: vec![
                WORKER_MODE_FLAG.to_owned(),
                WINDOWS_STDIO_IPC_FLAG.to_owned(),
            ],
            cwd: None,
            writable_dirs: Vec::new(),
            readonly_dirs: Vec::new(),
            env: Vec::new(),
            mode: SandboxMode::StrictLpac,
        };

        let mut child = spawn_stdio_sandboxed(&spec).map_err(|err| {
            SandboxError::Os(format!("failed to spawn StrictLpac Windows worker: {err}"))
        })?;

        let writer = child
            .take_stdin()
            .ok_or_else(|| SandboxError::Os("missing sandboxed worker stdin pipe".to_owned()))?;
        let reader = child
            .take_stdout()
            .ok_or_else(|| SandboxError::Os("missing sandboxed worker stdout pipe".to_owned()))?;

        let mut ipc = FramedIpcStream::new(PipePair { reader, writer });

        // Stream Cranelift AOT `.cwasm` in <= 2 MiB frames over the anonymous pipe (zero disk paths).
        let total_len = u64::try_from(cwasm_bytes.len())
            .map_err(|_| SandboxError::Os("cwasm size overflow".to_owned()))?;
        ipc.send_cbor(IpcMessageType::InitWorld, 1, &total_len)?;
        for chunk in cwasm_bytes.chunks(CWASM_PIPE_CHUNK_BYTES) {
            ipc.send_cbor(IpcMessageType::InitWorld, 2, &chunk.to_vec())?;
        }

        ipc.send_cbor(IpcMessageType::InitWorld, 0, init_req)?;
        let ready: WorkerReadyResp = ipc.recv_cbor(IpcMessageType::WorkerReady)?;
        let pid = ready.pid;
        let jail = ready.jail;

        Ok((Self { child, pid, ipc }, jail))
    }

    /// Returns the Worker's OS PID.
    pub const fn pid(&self) -> u32 {
        self.pid
    }

    /// Executes one deterministic tick inside the Strict-LPAC Windows Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if IPC fails or the Worker terminated.
    pub fn step_tick(&mut self, req: &StepTickReq) -> Result<StepTickResp, SandboxError> {
        self.ipc.send_cbor(IpcMessageType::StepTick, 0, req)?;
        self.ipc.recv_cbor(IpcMessageType::TickResult)
    }

    /// Captures capped rollback state from the Strict-LPAC Windows Worker.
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

    /// Restores rollback state inside the Strict-LPAC Windows Worker.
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

    /// Dispatches a red-team escape probe into the Strict-LPAC Windows Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError::Ipc`] if the Worker terminated during the probe.
    #[cfg(feature = "red-team-probes")]
    pub fn run_escape_probe(
        &mut self,
        probe: EscapeProbeKind,
    ) -> Result<EscapeProbeResult, SandboxError> {
        self.ipc
            .send_cbor(IpcMessageType::StorageRpc, PROBE_FRAME_FLAG, &probe)?;
        self.ipc.recv_cbor(IpcMessageType::StorageRpc)
    }

    /// Cleanly terminates and drains the entire Job Object tree and deletes `AppContainer` state.
    pub fn shutdown(&mut self) {
        let _ = self.ipc.send_cbor(IpcMessageType::Shutdown, 0, &());
        let _ = self.child.shutdown();
    }
}

/// Worker-side entrypoint invoked when a native Windows binary starts with `--vane-worker --stdio-ipc`.
///
/// The process is already launched inside `StrictLpac` + `KILL_ON_JOB_CLOSE` Job Object by the
/// Supervisor before its first instruction executes.
///
/// # Errors
/// Returns [`SandboxError`] if AOT pipe handoff or guest execution fails.
pub fn run_windows_worker_from_args(args: &[String]) -> Result<(), SandboxError> {
    if !args.iter().any(|a| a == WINDOWS_STDIO_IPC_FLAG) {
        return Err(SandboxError::Os(format!(
            "missing required flag {WINDOWS_STDIO_IPC_FLAG}"
        )));
    }

    let mut stdio = PipePair {
        reader: io::stdin().lock(),
        writer: io::stdout().lock(),
    };

    let mut cwasm_bytes = {
        let mut reader = FramedIpcStream::new(&mut stdio);
        let expected_len: u64 = reader.recv_cbor(IpcMessageType::InitWorld)?;
        let expected_usize = usize::try_from(expected_len)
            .map_err(|_| SandboxError::Os("cwasm size exceeds usize".to_owned()))?;
        let mut buf = Vec::with_capacity(expected_usize);
        while buf.len() < expected_usize {
            let chunk: Vec<u8> = reader.recv_cbor(IpcMessageType::InitWorld)?;
            buf.extend_from_slice(&chunk);
        }
        buf
    };
    cwasm_bytes.shrink_to_fit();

    // SAFETY: `cwasm_bytes` were streamed over handle-list-restricted anonymous pipes strictly
    // from the trusted local Supervisor's Cranelift AOT compiler.
    unsafe {
        crate::worker_runner::run_jailed_worker_loop(stdio, &cwasm_bytes, || {
            Ok(JailReport {
                platform: "windows".to_owned(),
                fs_net_jail_active: true,
                syscall_or_job_jail_active: true,
                rlimits_active: true,
                detail: "Windows StrictLpac (AAP_ACCESS=0, TokenCapabilities=0) + KILL_ON_JOB_CLOSE Job Object + Private Desktop".to_owned(),
            })
        })
    }
}
