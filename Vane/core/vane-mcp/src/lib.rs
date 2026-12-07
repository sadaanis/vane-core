//! Studio-only Embedded Vane MCP AI Engine (`rmcp 3.12.1` + `bevy_remote 0.20.1`).
//!
//! Strictly compiled only into Vane VANTAGE Studio targets (`vane-vantage-linux` and
//! `vane-vantage-windows`), never into client or dedicated server builds.

pub mod brp_bridge;
pub mod ingest_pipeline;
pub mod server;
pub mod tools;
pub mod undo_tx;

use bevy::prelude::*;
use thiserror::Error;

pub use brp_bridge::{
    BrpBridgePlugin, BrpRequest, BrpResponse, BrpRpcError, dispatch_brp_json_rpc,
};
pub use ingest_pipeline::{
    IngestedAssetReport, ingest_audio_asset, ingest_mesh_asset, ingest_texture_asset,
};
pub use server::{McpBatchStep, VaneMcpDispatcher, VaneMcpServer, VaneMcpWorkspaceState};
pub use undo_tx::McpUndoGuard;

/// Errors raised across `vane-mcp` dispatch, BRP JSON-RPC, shader guardrails, or asset ingestion.
#[derive(Debug, Error)]
pub enum McpError {
    /// Caller supplied missing or malformed JSON parameters.
    #[error("invalid MCP arguments: {0}")]
    InvalidArgs(String),
    /// Requested entity, audio bus, or tool identifier was not found.
    #[error("resource not found: {0}")]
    NotFound(String),
    /// `vane-shader-guard` rejected untrusted WGSL/WESL code.
    #[error("shader guard violation: {0}")]
    ShaderGuard(String),
    /// Asset ingestion pipeline (`uvunwrap` / `vane-lod` / `oxijolt` / `ebur128`) failure.
    #[error("asset ingestion failed: {0}")]
    Ingest(String),
    /// Underlying Studio subsystem or physics failure.
    #[error("studio error: {0}")]
    Studio(String),
    /// HTTP generative inference endpoint error.
    #[error("network/generative endpoint error: {0}")]
    Network(String),
}

/// Bevy plugin registering Bevy `0.20.1` `RemotePlugin` via [`BrpBridgePlugin`].
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneMcpPlugin;

impl Plugin for VaneMcpPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(BrpBridgePlugin);
    }
}
