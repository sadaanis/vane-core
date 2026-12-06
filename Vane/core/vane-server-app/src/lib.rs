//! Shared Vane Dedicated Server Supervisor & OS-Jailed Worker runtime.
//!
//! Both `Linux/Server` and `Windows/Server` delegate to this single source of truth so server
//! orchestration, Cranelift AOT compilation, Worker health monitoring, and automatic Worker
//! recycling on trap/overrun are never duplicated across OS directories.

pub mod auth;
pub mod blobs;
pub mod blocklist;
pub mod chat_moderation;
pub mod heartbeat;
pub mod host_callbacks;
pub mod planet_runtime;
pub mod storage;
pub mod supervisor;

use std::path::Path;

use tracing::info;
use vane_sandbox::{JailedWorkerHandle, SandboxError, WORKER_MODE_FLAG, WorkerInitReq};
use vane_wasm_host::VaneWasmEngine;

pub use auth::{ServerAuthMode, ServerAuthenticator};
pub use blobs::{ServerBlobHost, ServerBlobHostConfig};
pub use blocklist::SafetyBlocklistStore;
pub use chat_moderation::{
    ChatBlockReason, ChatModerationConfig, ChatModerationOutcome, ChatModerator,
    MAX_CHAT_MESSAGE_BYTES,
};
pub use heartbeat::{
    DEFAULT_HEARTBEAT_INTERVAL, HeartbeatConfig, OFFICIAL_CONTROL_PLANE_URL, ServerHeartbeatClient,
};
pub use host_callbacks::ServerHostCallbacks;
pub use planet_runtime::PlanetaryServerRuntime;
pub use storage::{RedbWorldStore, StorageError, StorageQuotaConfig, StoredRecord};
pub use supervisor::{ServerSupervisor, SupervisorConfig};
pub use vane_gameplay_kit::{CombatRewindBuffer, PlatformClient};

/// Checks whether the current process was re-executed in OS-jailed Worker mode (`--vane-worker`).
pub fn is_worker_mode(args: &[String]) -> bool {
    args.iter().any(|arg| arg == WORKER_MODE_FLAG)
}

/// Runs the platform-specific jailed Worker entrypoint when launched with `--vane-worker`.
///
/// # Errors
/// Returns [`SandboxError`] if OS jail lockdown, AOT deserialization, or IPC fails.
pub fn run_worker_entrypoint(args: &[String]) -> Result<(), SandboxError> {
    #[cfg(target_os = "linux")]
    {
        vane_sandbox::linux::run_linux_worker_from_args(args)
    }
    #[cfg(target_os = "windows")]
    {
        vane_sandbox::windows::run_windows_worker_from_args(args)
    }
}

/// Precompiles a raw `.wasm` component via Cranelift AOT and spawns an OS-jailed Worker process.
///
/// # Errors
/// Returns [`SandboxError`] on AOT compilation failure or OS sandbox spawn failure.
pub fn compile_and_spawn_worker(
    worker_executable: &Path,
    wasm_bytes: &[u8],
    init_req: &WorkerInitReq,
) -> Result<JailedWorkerHandle, SandboxError> {
    let engine = VaneWasmEngine::new_production()?;
    let cwasm = engine.precompile_component(wasm_bytes)?;
    let handle = JailedWorkerHandle::spawn(worker_executable, &cwasm, init_req)?;
    info!(
        pid = handle.pid(),
        platform = %handle.jail_report().platform,
        fs_net_jail = handle.jail_report().fs_net_jail_active,
        syscall_or_job = handle.jail_report().syscall_or_job_jail_active,
        detail = %handle.jail_report().detail,
        "Spawned OS-jailed Vane Worker"
    );
    Ok(handle)
}
