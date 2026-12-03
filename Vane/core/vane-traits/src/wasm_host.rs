//! Abstraction seam over guest WebAssembly component execution (Wasmtime on desktop/server,
//! browser native WebAssembly + Component Model shim on WebGPU builds).

use thiserror::Error;

/// Execution privilege profile for a loaded WebAssembly guest component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestRole {
    /// Client-side prediction & presentation module (`guest-module`, zero `storage` capability).
    Client,
    /// Server-side authoritative simulation module (`server-guest-module`, quota-enforced `storage`).
    Server,
}

/// Errors returned by a [`WasmHost`] implementation.
#[derive(Debug, Error)]
pub enum WasmHostError {
    /// Guest execution exceeded its per-tick wall-clock epoch budget.
    #[error("guest execution interrupted: exceeded {budget_ms} ms epoch deadline")]
    EpochInterrupted {
        /// Configured wall-clock budget in milliseconds.
        budget_ms: u64,
    },
    /// Guest attempted to exceed configured memory, table, or instance quotas.
    #[error("guest resource limit exceeded: {0}")]
    ResourceLimitExceeded(String),
    /// Guest rollback payload exceeded the configured per-entity ceiling.
    #[error("guest rollback buffer ({actual} bytes) exceeds cap ({max} bytes)")]
    RollbackCapExceeded {
        /// Bytes returned by guest.
        actual: usize,
        /// Configured ceiling (`<= 16_384`).
        max: usize,
    },
    /// Guest imported an unauthorized interface (e.g., client importing `storage`).
    #[error("unauthorized guest capability import: {0}")]
    UnauthorizedCapability(String),
    /// Component compilation, instantiation, or trap error.
    #[error("wasm runtime error: {0}")]
    Runtime(String),
}

/// Canonical host interface driving a deterministic sandboxed WebAssembly guest component.
pub trait WasmHost: Send {
    /// Initializes guest state deterministically from the world's 64-bit seed.
    ///
    /// # Errors
    /// Returns [`WasmHostError`] on trap, memory limit breach, or epoch interruption.
    fn init(&mut self, world_seed: u64, budget_ms: u64) -> Result<(), WasmHostError>;

    /// Executes one deterministic fixed-step simulation tick (`60 Hz`).
    ///
    /// # Errors
    /// Returns [`WasmHostError`] if execution traps or exceeds `budget_ms`.
    fn tick(&mut self, tick_index: u32, dt_secs: f32, budget_ms: u64) -> Result<(), WasmHostError>;

    /// Captures compact rollback state for `entity_id`, enforcing the per-entity byte ceiling.
    ///
    /// # Errors
    /// Returns [`WasmHostError::RollbackCapExceeded`] if the returned slice exceeds the cap.
    fn save_rollback_state(
        &mut self,
        entity_id: u64,
        budget_ms: u64,
    ) -> Result<Vec<u8>, WasmHostError>;

    /// Restores rollback state for `entity_id` during deterministic misprediction replay.
    ///
    /// # Errors
    /// Returns [`WasmHostError`] if `bytes` exceeds the cap or guest traps.
    fn load_rollback_state(
        &mut self,
        entity_id: u64,
        bytes: &[u8],
        budget_ms: u64,
    ) -> Result<(), WasmHostError>;
}
