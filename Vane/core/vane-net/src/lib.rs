//! Server-authoritative multiplayer netcode for Project Vane:
//! - Custom `iroh 1.6.0` QUIC transport (`IrohQuicTransport` implementing `vane_traits::Transport`
//!   + Bevy `lightyear 0.31.0` / `lightyear_link::Link` + `RawClient`/`RawServer` adapter).
//! - Host-replicated compile-time components (`VaneTransform`, `VaneVelocity`, `VaneEntityMeta`,
//!   `GuestStateBag` with XOR+LZ4 diff compression and hard `16 KiB` ceiling).
//! - `leafwing-input-manager 0.22.0` normalized action mapping (`vane:input`).
//! - Deterministic Host/Guest Rollback Coordinator (`oxijolt` snapshots + Wasmtime rollback state
//!   + JSONL trace log).
//! - Deterministic Lockstep-Lite Replay & Spectator Journal (`~2–4 KB/s` per player).

pub mod components;
pub mod input;
pub mod iroh_transport;
pub mod replay_journal;
pub mod rollback;

use thiserror::Error;

pub use components::{GuestStateBag, MAX_GUEST_STATE_BYTES, VaneEntityMeta, VaneProtocolPlugin};
pub use input::{
    NormalizedInputFrame, VaneAction, apply_radial_deadzone, default_vane_input_map,
    extract_normalized_input,
};
pub use iroh_transport::{
    IrohClientLink, IrohEndpointConfig, IrohEvent, IrohLightyearPlugin, IrohQuicTransport,
    IrohServerEndpoint, VANE_GAME_ALPN,
};
pub use replay_journal::{LockstepReplayJournal, ReplayHeader, TickInputDelta};
pub use rollback::{AuthoritativeEntityState, RollbackTraceEntry, VaneRollbackCoordinator};

/// Errors produced by Project Vane networking, transport, rollback, or replay subsystems.
#[derive(Debug, Error)]
pub enum NetError {
    /// Underlying `iroh` QUIC endpoint, connection, datagram, or stream failure.
    #[error("iroh transport error: {0}")]
    Iroh(String),
    /// Binary codec or CBOR/LZ4 serialization error.
    #[error("net codec error: {0}")]
    Codec(String),
    /// Guest rollback state bag exceeded the hard `16 KiB` protocol cap.
    #[error("guest state bag size {actual} exceeds hard cap {max} bytes")]
    GuestStateCapExceeded {
        /// Actual byte length.
        actual: usize,
        /// Hard maximum allowed bytes (`16,384`).
        max: usize,
    },
    /// Physics rollback or query error during misprediction replay.
    #[error("physics rollback error: {0}")]
    Physics(#[from] vane_physics::PhysicsError),
    /// Wasmtime guest rollback error.
    #[error("wasm rollback error: {0}")]
    Wasm(#[from] vane_traits::WasmHostError),
    /// Replay journal integrity digest mismatch or truncated stream.
    #[error("replay journal integrity error: {0}")]
    ReplayIntegrity(String),
}
