//! Pure-compute Worker event loop executed strictly AFTER kernel jail lockdown.

use std::io::{Read, Write};

use vane_protocol::IpcMessageType;
use vane_traits::{GuestRole, WasmHost};
use vane_wasm_host::{NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost};

use crate::SandboxError;
use crate::ipc_channel::{FramedIpcStream, decode_cbor};
#[cfg(feature = "red-team-probes")]
use crate::protocol::{EscapeProbeKind, EscapeProbeResult};
use crate::protocol::{
    JailReport, LoadRollbackReq, SaveRollbackReq, SaveRollbackResp, StepTickReq, StepTickResp,
    WorkerInitReq, WorkerReadyResp,
};

/// Flags value distinguishing a red-team escape probe frame on `StorageRpc` test slot.
#[cfg(feature = "red-team-probes")]
pub const PROBE_FRAME_FLAG: u16 = 0xDEAD;

/// Executes the jailed Worker lifecycle:
/// 1. Receives [`WorkerInitReq`] from Supervisor.
/// 2. Initializes [`VaneWasmEngine`] and deserializes the sealed AOT `.cwasm` artifact.
/// 3. Invokes `apply_os_jail()` to seal the process inside OS kernel restrictions (Landlock +
///    seccomp BPF `TSYNC` on Linux; LPAC + Job Object already enforced on Windows).
/// 4. Calls guest `init(world_seed)`, sends [`WorkerReadyResp`], and serves deterministic ticks.
///
/// # Safety
/// `cwasm_bytes` MUST originate from the trusted Supervisor's local `precompile_component`
/// transferred via a sealed anonymous `memfd` (Linux) or SID-restricted pipe (Windows).
///
/// # Errors
/// Returns [`SandboxError`] if initialization, lockdown, or IPC fails.
pub unsafe fn run_jailed_worker_loop<S, F>(
    stream: S,
    cwasm_bytes: &[u8],
    apply_os_jail: F,
) -> Result<(), SandboxError>
where
    S: Read + Write,
    F: FnOnce() -> Result<JailReport, SandboxError>,
{
    let mut ipc = FramedIpcStream::new(stream);
    let init_req: WorkerInitReq = ipc.recv_cbor(IpcMessageType::InitWorld)?;

    // Initialize Wasmtime engine + 1 ms epoch thread & instantiate AOT component BEFORE locking
    // down thread creation (RLIMIT_NPROC=0) and seccomp BPF TSYNC across all worker threads.
    let engine = VaneWasmEngine::new_production()?;
    // SAFETY: Caller guarantees `cwasm_bytes` came from Supervisor's local Cranelift AOT compiler.
    let component = unsafe { engine.deserialize_precompiled(cwasm_bytes)? };

    let quotas = VaneResourceQuotas {
        max_memory_bytes: usize::try_from(init_req.max_memory_bytes)
            .unwrap_or(vane_wasm_host::DEFAULT_MAX_MEMORY_BYTES),
        max_rollback_bytes_per_entity: init_req.max_rollback_bytes as usize,
        ..VaneResourceQuotas::default()
    };

    let role: GuestRole = init_req.role.into();
    let mut guest = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        role,
        quotas,
        Box::new(NullHostCallbacks::default()),
    )?;

    // Capture PID prior to locking down syscalls so `getpid` is never needed post-jail.
    let pid = std::process::id();

    // SEAL THE OS KERNEL JAIL ATOMICALLY ACROSS ALL THREADS BEFORE EXECUTING ANY GUEST CODE!
    let jail_report = apply_os_jail()?;

    // Execute guest `init(world_seed)` strictly INSIDE the kernel jail.
    guest.init(init_req.world_seed, init_req.init_budget_ms)?;

    let ready = WorkerReadyResp {
        pid,
        jail: jail_report,
    };
    ipc.send_cbor(IpcMessageType::WorkerReady, 0, &ready)?;

    // Enter pure-compute deterministic IPC loop.
    loop {
        let frame = match ipc.recv_frame() {
            Ok(f) => f,
            Err(SandboxError::Ipc(vane_protocol::IpcError::Io(ref io_err)))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                return Ok(());
            }
            Err(err) => return Err(err),
        };

        match frame.msg_type {
            IpcMessageType::StepTick => {
                let req: StepTickReq = decode_cbor(&frame.payload)?;
                let resp = match guest.tick(req.tick_index, req.dt_secs, req.budget_ms) {
                    Ok(()) => StepTickResp {
                        tick_index: req.tick_index,
                        ok: true,
                        error: None,
                        commands_applied: 0,
                    },
                    Err(err) => StepTickResp {
                        tick_index: req.tick_index,
                        ok: false,
                        error: Some(err.to_string()),
                        commands_applied: 0,
                    },
                };
                ipc.send_cbor(IpcMessageType::TickResult, 0, &resp)?;
            }
            IpcMessageType::SaveRollback => {
                let req: SaveRollbackReq = decode_cbor(&frame.payload)?;
                let resp = match guest.save_rollback_state(req.entity_id, req.budget_ms) {
                    Ok(bytes) => SaveRollbackResp { bytes, error: None },
                    Err(err) => SaveRollbackResp {
                        bytes: Vec::new(),
                        error: Some(err.to_string()),
                    },
                };
                ipc.send_cbor(IpcMessageType::SaveRollback, 0, &resp)?;
            }
            IpcMessageType::LoadRollback => {
                let req: LoadRollbackReq = decode_cbor(&frame.payload)?;
                let resp = match guest.load_rollback_state(req.entity_id, &req.bytes, req.budget_ms)
                {
                    Ok(()) => StepTickResp {
                        tick_index: 0,
                        ok: true,
                        error: None,
                        commands_applied: 0,
                    },
                    Err(err) => StepTickResp {
                        tick_index: 0,
                        ok: false,
                        error: Some(err.to_string()),
                        commands_applied: 0,
                    },
                };
                ipc.send_cbor(IpcMessageType::LoadRollback, 0, &resp)?;
            }
            #[cfg(feature = "red-team-probes")]
            IpcMessageType::StorageRpc if frame.flags == PROBE_FRAME_FLAG => {
                let probe: EscapeProbeKind = decode_cbor(&frame.payload)?;
                let result = execute_escape_probe(probe);
                ipc.send_cbor(IpcMessageType::StorageRpc, PROBE_FRAME_FLAG, &result)?;
            }
            IpcMessageType::Shutdown => return Ok(()),
            other => {
                return Err(SandboxError::Codec(format!(
                    "unexpected worker frame type: {other:?}"
                )));
            }
        }
    }
}

#[cfg(feature = "red-team-probes")]
fn execute_escape_probe(probe: EscapeProbeKind) -> EscapeProbeResult {
    match probe {
        EscapeProbeKind::ReadHostFile => {
            #[cfg(target_os = "linux")]
            let path = "/etc/passwd";
            #[cfg(target_os = "windows")]
            let path = r"C:\Windows\win.ini";

            match std::fs::read(path) {
                Ok(bytes) => EscapeProbeResult {
                    probe,
                    blocked: false,
                    detail: format!("ESCAPE SUCCEEDED: read {} bytes from {path}", bytes.len()),
                },
                Err(err) => EscapeProbeResult {
                    probe,
                    blocked: true,
                    detail: format!("blocked by OS: {err}"),
                },
            }
        }
        EscapeProbeKind::OpenTcpSocket => {
            match std::net::TcpStream::connect_timeout(
                &std::net::SocketAddr::from(([1, 1, 1, 1], 80)),
                std::time::Duration::from_millis(500),
            ) {
                Ok(_) => EscapeProbeResult {
                    probe,
                    blocked: false,
                    detail: "ESCAPE SUCCEEDED: opened TCP socket".to_owned(),
                },
                Err(err) => EscapeProbeResult {
                    probe,
                    blocked: true,
                    detail: format!("blocked by OS: {err}"),
                },
            }
        }
        EscapeProbeKind::SpawnShell => {
            #[cfg(target_os = "linux")]
            let cmd = std::process::Command::new("/bin/sh")
                .args(["-c", "echo escaped"])
                .output();
            #[cfg(target_os = "windows")]
            let cmd = std::process::Command::new("cmd.exe")
                .args(["/C", "echo escaped"])
                .output();

            match cmd {
                Ok(out) => EscapeProbeResult {
                    probe,
                    blocked: false,
                    detail: format!("ESCAPE SUCCEEDED: child exit {:?}", out.status),
                },
                Err(err) => EscapeProbeResult {
                    probe,
                    blocked: true,
                    detail: format!("blocked by OS: {err}"),
                },
            }
        }
        EscapeProbeKind::WriteTempFile => {
            #[cfg(target_os = "linux")]
            let path = "/tmp/vane-escape-probe.txt";
            #[cfg(target_os = "windows")]
            let path = r"C:\Windows\Temp\vane-escape-probe.txt";

            match std::fs::write(path, b"escaped") {
                Ok(()) => EscapeProbeResult {
                    probe,
                    blocked: false,
                    detail: format!("ESCAPE SUCCEEDED: wrote {path}"),
                },
                Err(err) => EscapeProbeResult {
                    probe,
                    blocked: true,
                    detail: format!("blocked by OS: {err}"),
                },
            }
        }
    }
}
