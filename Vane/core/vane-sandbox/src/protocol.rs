//! Typed CBOR payloads exchanged inside `vane_protocol::IpcFrame` between Supervisor and Worker.

use serde::{Deserialize, Serialize};
use vane_traits::GuestRole;

/// Wire-serializable mirror of [`GuestRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerWireRole {
    /// Client untrusted module (`guest-module`, no `storage`).
    Client,
    /// Server authoritative module (`server-guest-module`, quota-enforced `storage`).
    Server,
}

impl From<GuestRole> for WorkerWireRole {
    fn from(value: GuestRole) -> Self {
        match value {
            GuestRole::Client => Self::Client,
            GuestRole::Server => Self::Server,
        }
    }
}

impl From<WorkerWireRole> for GuestRole {
    fn from(value: WorkerWireRole) -> Self {
        match value {
            WorkerWireRole::Client => Self::Client,
            WorkerWireRole::Server => Self::Server,
        }
    }
}

/// Supervisor -> Worker initialization parameters sent prior to first simulation tick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerInitReq {
    /// 64-bit deterministic procedural world seed.
    pub world_seed: u64,
    /// Execution privilege profile (`Client` vs `Server`).
    pub role: WorkerWireRole,
    /// Per-entity rollback byte cap (`<= 16_384`).
    pub max_rollback_bytes: u32,
    /// Guest linear memory limit (`<= 128 MiB`).
    pub max_memory_bytes: u64,
    /// Initial wall-clock `init()` deadline in milliseconds.
    pub init_budget_ms: u64,
}

/// Telemetry proving which kernel isolation rings succeeded inside the Worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JailReport {
    /// Operating system identifier (`"linux"` or `"windows"`).
    pub platform: String,
    /// True if filesystem/network default-deny jail (`landlock` or AppContainer/LPAC) is active.
    pub fs_net_jail_active: bool,
    /// True if syscall allowlist (`seccompiler` BPF `TSYNC`) or Win32 Job Object is active.
    pub syscall_or_job_jail_active: bool,
    /// True if OS resource limits (`RLIMIT_*` or Job memory/process caps) are active.
    pub rlimits_active: bool,
    /// Human-readable enforcement detail (e.g. `"Landlock FullyEnforced + Seccomp TSYNC"`).
    pub detail: String,
}

/// Worker -> Supervisor readiness acknowledgement emitted strictly AFTER kernel lockdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerReadyResp {
    /// Worker OS PID.
    pub pid: u32,
    /// Active kernel isolation status.
    pub jail: JailReport,
}

/// Supervisor -> Worker fixed-step tick request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepTickReq {
    /// Monotonic deterministic tick counter.
    pub tick_index: u32,
    /// Fixed delta time in seconds (`1.0 / 60.0`).
    pub dt_secs: f32,
    /// Wall-clock Wasmtime epoch ceiling in milliseconds.
    pub budget_ms: u64,
}

/// Worker -> Supervisor tick completion report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTickResp {
    /// Completed tick index.
    pub tick_index: u32,
    /// True when guest tick succeeded within budget.
    pub ok: bool,
    /// Optional trap/epoch/limit error string.
    pub error: Option<String>,
    /// Number of decoded command records applied during this tick.
    pub commands_applied: u32,
}

/// Supervisor -> Worker rollback state capture request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveRollbackReq {
    /// Target predicted entity ID.
    pub entity_id: u64,
    /// Wall-clock deadline in milliseconds.
    pub budget_ms: u64,
}

/// Worker -> Supervisor rollback state capture payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveRollbackResp {
    /// Captured rollback bytes (validated `<= max_rollback_bytes`).
    pub bytes: Vec<u8>,
    /// Optional error message if guest trapped or exceeded rollback cap.
    pub error: Option<String>,
}

/// Supervisor -> Worker rollback state restore request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadRollbackReq {
    /// Target predicted entity ID.
    pub entity_id: u64,
    /// Confirmed rollback bytes to restore.
    pub bytes: Vec<u8>,
    /// Wall-clock deadline in milliseconds.
    pub budget_ms: u64,
}

/// Adversarial escape attempts executed ONLY inside `--features red-team-probes` test builds.
#[cfg(feature = "red-team-probes")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EscapeProbeKind {
    /// Attempt to read a real Supervisor-owned host secret file on disk (outside any jail profile).
    ReadHostFile(String),
    /// Attempt to create and connect a TCP socket to `1.1.1.1:80`.
    OpenTcpSocket,
    /// Attempt to execute `/bin/sh` or `cmd.exe`.
    SpawnShell,
    /// Attempt to write a file in `/tmp` or `C:\Windows\Temp`.
    WriteTempFile,
}

/// Result returned if the OS denied an escape attempt with an errno/Win32 error rather than `SIGSYS`.
#[cfg(feature = "red-team-probes")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscapeProbeResult {
    /// Probe that was attempted.
    pub probe: EscapeProbeKind,
    /// MUST be `true` — indicates the OS kernel rejected the escape attempt.
    pub blocked: bool,
    /// OS error code/message proving denial.
    pub detail: String,
}
