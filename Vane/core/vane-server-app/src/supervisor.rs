//! Outer Supervisor lifecycle managing Cranelift AOT compilation, jailed Worker spawning,
//! sustained overrun detection, and automatic Worker recycling.

use std::path::PathBuf;

use tracing::{info, warn};
use vane_sandbox::{JailedWorkerHandle, SandboxError, StepTickReq, StepTickResp, WorkerInitReq};
use vane_wasm_host::VaneWasmEngine;

/// Configuration governing the outer Dedicated Server Supervisor.
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    /// Path to the self-executable spawned with `--vane-worker`.
    pub worker_executable: PathBuf,
    /// Per-tick guest CPU epoch deadline in milliseconds (`4..=10 ms` default `8 ms`).
    pub tick_budget_ms: u64,
    /// Consecutive tick overruns/traps before automatically recycling the jailed Worker.
    pub max_consecutive_overruns: u32,
}

/// Outer Dedicated Server Supervisor owning AOT compilation and jailed Worker lifecycle.
pub struct ServerSupervisor {
    config: SupervisorConfig,
    cwasm_bytes: Vec<u8>,
    init_req: WorkerInitReq,
    worker: JailedWorkerHandle,
    consecutive_overruns: u32,
    recycle_count: u32,
}

impl ServerSupervisor {
    /// Precompiles `wasm_bytes` with Cranelift AOT and boots the initial OS-jailed Worker.
    ///
    /// # Errors
    /// Returns [`SandboxError`] if AOT compilation or initial Worker spawn fails.
    pub fn start(
        config: SupervisorConfig,
        wasm_bytes: &[u8],
        init_req: WorkerInitReq,
    ) -> Result<Self, SandboxError> {
        let engine = VaneWasmEngine::new_production()?;
        let cwasm_bytes = engine.precompile_component(wasm_bytes)?;
        let worker = JailedWorkerHandle::spawn(&config.worker_executable, &cwasm_bytes, &init_req)?;

        info!(
            pid = worker.pid(),
            jail = %worker.jail_report().detail,
            "Dedicated Server Supervisor booted jailed Worker"
        );

        Ok(Self {
            config,
            cwasm_bytes,
            init_req,
            worker,
            consecutive_overruns: 0,
            recycle_count: 0,
        })
    }

    /// Executes one authoritative fixed-step tick, automatically recycling the jailed Worker if
    /// it traps repeatedly or is killed by the OS kernel jail (`SIGSYS` / Job Object).
    ///
    /// # Errors
    /// Returns [`SandboxError`] only if Worker respawn itself fails.
    pub fn step_authoritative_tick(
        &mut self,
        tick_index: u32,
        dt_secs: f32,
    ) -> Result<StepTickResp, SandboxError> {
        let req = StepTickReq {
            tick_index,
            dt_secs,
            budget_ms: self.config.tick_budget_ms,
        };

        match self.worker.step_tick(&req) {
            Ok(resp) if resp.ok => {
                self.consecutive_overruns = 0;
                Ok(resp)
            }
            Ok(resp) => {
                self.consecutive_overruns += 1;
                warn!(
                    tick_index,
                    overruns = self.consecutive_overruns,
                    err = ?resp.error,
                    "Jailed Worker tick failed/overran budget"
                );
                if self.consecutive_overruns >= self.config.max_consecutive_overruns {
                    self.recycle_worker()?;
                }
                Ok(resp)
            }
            Err(err) => {
                warn!(
                    tick_index,
                    error = %err,
                    "Jailed Worker died or severed IPC; recycling isolated Worker"
                );
                self.recycle_worker()?;
                Ok(StepTickResp {
                    tick_index,
                    ok: false,
                    error: Some(format!("worker recycled after fatal termination: {err}")),
                    commands_applied: 0,
                })
            }
        }
    }

    /// Returns a reference to the active [`JailedWorkerHandle`].
    pub fn worker(&self) -> &JailedWorkerHandle {
        &self.worker
    }

    /// Returns a mutable reference to the active [`JailedWorkerHandle`].
    pub fn worker_mut(&mut self) -> &mut JailedWorkerHandle {
        &mut self.worker
    }

    /// Returns how many times the Supervisor has recycled the jailed Worker.
    pub const fn recycle_count(&self) -> u32 {
        self.recycle_count
    }

    fn recycle_worker(&mut self) -> Result<(), SandboxError> {
        let fresh = JailedWorkerHandle::spawn(
            &self.config.worker_executable,
            &self.cwasm_bytes,
            &self.init_req,
        )?;
        let old = std::mem::replace(&mut self.worker, fresh);
        old.shutdown();
        self.consecutive_overruns = 0;
        self.recycle_count += 1;
        info!(
            new_pid = self.worker.pid(),
            recycles = self.recycle_count,
            "Recycled OS-jailed Worker cleanly"
        );
        Ok(())
    }
}
