//! Code, sub-500 ms Wasm Hot-Reload, and `Ctrl+F5` Multiplayer Lab MCP tools.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vane_studio_app::{
    HotReloadManager, MultiplayerLabSession, NetEmulationProfile, StudioConsoleLog,
};

use crate::McpError;

/// Parameters for `net_run_multiplayer_lab`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RunMultiplayerLabArgs {
    /// Fixed `60 Hz` ticks to step across 1 server + 2 loopback clients.
    pub tick_count: u32,
    /// Synthetic RTT latency in ms (`0..=500`).
    pub rtt_ms: u32,
    /// Synthetic packet loss percentage (`0.0..=25.0`).
    pub packet_loss_pct: f32,
}

/// Summary returned by [`net_run_multiplayer_lab`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiplayerLabReport {
    /// Final simulation tick index.
    pub current_tick: u32,
    /// Number of divergent frames recorded (`0` = deterministic parity across Server + 2 clients).
    pub divergent_frames: usize,
}

/// Hot-reloads a compiled Wasm Component Model binary inside [`HotReloadManager`] while preserving
/// guest rollback state and logging metrics into [`StudioConsoleLog`].
///
/// # Errors
/// Returns [`McpError::Studio`] if hot-reload compilation or instantiation fails.
pub fn code_hot_reload_wasm(
    manager: &mut HotReloadManager,
    wasm_bytes: &[u8],
    tracked_entity_id: u64,
    world_seed: u64,
    console: &mut StudioConsoleLog,
) -> Result<f64, McpError> {
    manager
        .reload_preserving_state(wasm_bytes, tracked_entity_id, world_seed, Some(console))
        .map_err(|err| McpError::Studio(err.to_string()))
}

/// Runs the embedded `Ctrl+F5` 1-server + 2-loopback-client Multiplayer Lab under `args` net
/// emulation and reports divergence counts.
pub fn net_run_multiplayer_lab(
    session: &mut MultiplayerLabSession,
    args: &RunMultiplayerLabArgs,
) -> MultiplayerLabReport {
    session.net_profile = NetEmulationProfile {
        rtt_ms: args.rtt_ms.min(500),
        jitter_ms: (args.rtt_ms / 8).min(60),
        packet_loss_pct: args.packet_loss_pct.clamp(0.0, 25.0),
    };
    session.step_ticks(args.tick_count.clamp(1, 2_000));
    MultiplayerLabReport {
        current_tick: session.current_tick,
        divergent_frames: session.scrubber.divergent_frame_count(),
    }
}

/// Scrubs [`MultiplayerLabSession`]'s deterministic Rollback Frame Scrubber to `tick`.
pub fn net_scrub_rollback_tick(
    session: &mut MultiplayerLabSession,
    tick: u32,
) -> Option<vane_studio_app::RollbackTickFrame> {
    session.scrubber.scrub_to_tick(tick).cloned()
}
