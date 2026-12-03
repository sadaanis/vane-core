//! Native OS two-process Supervisor/Worker isolation for Project Vane.
//!
//! Zero container daemons, zero Docker/Podman, zero Wine/Proton:
//! - **Linux:** Sealed anonymous `memfd_create` AOT `.cwasm` handoff + `AF_UNIX` `socketpair` IPC
//!   + `PR_SET_PDEATHSIG(SIGKILL)` + `landlock 0.4.8` empty default-deny ruleset
//!   + `RLIMIT_NPROC=0`/`RLIMIT_NOFILE=16`/`RLIMIT_CORE=0`
//!   + `seccompiler 0.5.0` BPF allowlist applied atomically across all threads (`TSYNC`).
//! - **Windows:** `AppContainer` / LPAC low-box token (`ziyuan-sandbox-windows` / Win32) with zero
//!   network capabilities + Win32 Job Object (`KILL_ON_JOB_CLOSE`, `ACTIVE_PROCESS=1`,
//!   `UILIMIT_ALL`, hard memory cap) + per-worker SID-restricted Named Pipe / anonymous IPC.

pub mod ipc_channel;
pub mod protocol;
pub mod worker_runner;

#[cfg(target_os = "linux")]
pub mod linux;

#[cfg(target_os = "windows")]
pub mod windows;

use std::path::Path;

use thiserror::Error;
use vane_protocol::IpcError;
use vane_traits::WasmHostError;

pub use ipc_channel::FramedIpcStream;
#[cfg(feature = "red-team-probes")]
pub use protocol::{EscapeProbeKind, EscapeProbeResult};
pub use protocol::{
    JailReport, LoadRollbackReq, SaveRollbackReq, SaveRollbackResp, StepTickReq, StepTickResp,
    WorkerInitReq, WorkerReadyResp, WorkerWireRole,
};

/// CLI flag passed when a Supervisor self-spawns its isolated Worker child process.
pub const WORKER_MODE_FLAG: &str = "--vane-worker";

/// Errors returned by the OS Supervisor or jailed Worker runtime.
#[derive(Debug, Error)]
pub enum SandboxError {
    /// Underlying OS process, pipe, or kernel jail error.
    #[error("os sandbox error: {0}")]
    Os(String),
    /// Binary IPC framing or EOF error (often indicates Worker was killed by seccomp/Job Object).
    #[error("worker ipc error: {0}")]
    Ipc(#[from] IpcError),
    /// CBOR payload encoding/decoding error.
    #[error("ipc payload codec error: {0}")]
    Codec(String),
    /// Wasmtime host error inside Worker.
    #[error("worker wasm error: {0}")]
    Wasm(#[from] WasmHostError),
    /// Worker exited unexpectedly (e.g. `SIGSYS` on forbidden syscall or OOM).
    #[error("jailed worker terminated unexpectedly: {0}")]
    WorkerTerminated(String),
}

/// Active handle to an OS-jailed Worker process controlled by the outer Supervisor.
pub struct JailedWorkerHandle {
    #[cfg(target_os = "linux")]
    inner: linux::LinuxWorkerHandle,
    #[cfg(target_os = "windows")]
    inner: windows::WindowsWorkerHandle,
    jail_report: JailReport,
}

impl JailedWorkerHandle {
    /// Spawns `worker_executable` in OS-jailed Worker mode, transfers the Cranelift AOT `.cwasm`
    /// artifact over an anonymous sealed channel (zero disk path exposure), and waits for the
    /// Worker to complete kernel lockdown and report [`JailReport`].
    ///
    /// # Errors
    /// Returns [`SandboxError`] if spawning, AOT handoff, kernel lockdown, or initial handshake fails.
    pub fn spawn(
        worker_executable: &Path,
        cwasm_bytes: &[u8],
        init_req: &WorkerInitReq,
    ) -> Result<Self, SandboxError> {
        #[cfg(target_os = "linux")]
        {
            let (inner, jail_report) =
                linux::LinuxWorkerHandle::spawn(worker_executable, cwasm_bytes, init_req)?;
            Ok(Self { inner, jail_report })
        }

        #[cfg(target_os = "windows")]
        {
            let (inner, jail_report) =
                windows::WindowsWorkerHandle::spawn(worker_executable, cwasm_bytes, init_req)?;
            Ok(Self { inner, jail_report })
        }
    }

    /// Returns the kernel lockdown telemetry reported by the Worker immediately after sealing itself.
    pub fn jail_report(&self) -> &JailReport {
        &self.jail_report
    }

    /// Returns the OS process identifier of the jailed Worker.
    pub fn pid(&self) -> u32 {
        self.inner.pid()
    }

    /// Executes one deterministic fixed-step simulation tick inside the jailed Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if IPC fails or the Worker was killed by the OS jail.
    pub fn step_tick(&mut self, req: &StepTickReq) -> Result<StepTickResp, SandboxError> {
        self.inner.step_tick(req)
    }

    /// Captures capped rollback state for an entity from the jailed Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] on IPC failure or rollback cap violation.
    pub fn save_rollback_state(
        &mut self,
        req: &SaveRollbackReq,
    ) -> Result<SaveRollbackResp, SandboxError> {
        self.inner.save_rollback_state(req)
    }

    /// Restores rollback state bytes into the jailed Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] on IPC failure or Worker error.
    pub fn load_rollback_state(&mut self, req: &LoadRollbackReq) -> Result<(), SandboxError> {
        self.inner.load_rollback_state(req)
    }

    /// Runs an automated red-team escape probe INSIDE the locked-down Worker process.
    ///
    /// Only available when built with `--features red-team-probes`.
    ///
    /// # Errors
    /// Returns [`SandboxError::Ipc`] or [`SandboxError::WorkerTerminated`] when the kernel
    /// immediately kills the Worker (`SECCOMP_RET_KILL_PROCESS` / `SIGSYS`), which is the
    /// expected hardened outcome on Linux.
    #[cfg(feature = "red-team-probes")]
    pub fn run_escape_probe(
        &mut self,
        probe: &EscapeProbeKind,
    ) -> Result<EscapeProbeResult, SandboxError> {
        self.inner.run_escape_probe(probe)
    }

    /// Cleanly terminates the jailed Worker process and reaps its exit status.
    pub fn shutdown(mut self) {
        self.inner.shutdown();
    }
}
