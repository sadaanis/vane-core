//! 128 m chunked CDLOD terrain clipmaps, 8-layer triplanar PBR height-blended splatmaps,
//! compute erosion & spline carving, GPU grass/foliage & impostors, `bevy_hanabi` VFX,
//! keyframe/active-ragdoll sequencer, `bevy_rerecast` navmesh, and `bevy_skein` Blender bridge.

pub mod blender_bridge;
pub mod brushes;
pub mod clipmap;
pub mod foliage;
pub mod navmesh;
pub mod sequencer;
pub mod splatmap;
pub mod splines;
pub mod vfx;

use bevy::prelude::*;
use thiserror::Error;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

pub use blender_bridge::{VaneBlenderBridgePlugin, VaneGltfComponentSet, parse_vane_gltf_extras};
pub use brushes::{
    TerrainStamp, TerrainStampKind, apply_hydraulic_erosion, apply_stamp, apply_thermal_erosion,
};
pub use clipmap::{TERRAIN_CELL_EDGE_M, TerrainCell128};
pub use foliage::{FoliageBender, FoliageInstance, FoliageScatterConfig, scatter_foliage_on_cell};
pub use navmesh::{DynamicObstacleCarver, NavmeshTileRegistry, VaneNavmeshPlugin};
pub use sequencer::{ActiveRagdollHandoff, ActiveRagdollMode, Keyframe, KeyframeTrack};
pub use splatmap::{TERRAIN_SPLAT_LAYERS, TerrainSplatCell, evaluate_height_blend};
pub use splines::{SplineCarveKind, TerrainSpline};
pub use vfx::{VaneVfxPlugin, create_atmospheric_entry_plasma_effect};

/// Embedded WGSL source for chunked 128 m `CDLOD` heightmap terrain & 8-layer triplanar splatmap.
pub const TERRAIN_CDLOD_WGSL: &str = include_str!("shaders/terrain_cdlod.wgsl");

/// Embedded WGSL source for thermal + hydraulic terrain erosion compute pass.
pub const EROSION_WGSL: &str = include_str!("shaders/erosion.wgsl");

/// Embedded WGSL source for wind-animated GPU grass/foliage vertex bend shader.
pub const FOLIAGE_WIND_WGSL: &str = include_str!("shaders/foliage_wind.wgsl");

/// Errors raised by `vane-terrain` editing, bridge parsing, physics sync, or shader validation.
#[derive(Debug, Error)]
pub enum TerrainError {
    /// Blender `glTF` extras JSON or `BEVY_skein` component payload could not be parsed.
    #[error("invalid glTF extras payload: {0}")]
    InvalidGltfExtras(String),
    /// Sequencer keyframe track failed validation (e.g. fewer than 2 keyframes or NaN timestamps).
    #[error("invalid sequencer track: {0}")]
    InvalidSequencerTrack(String),
    /// Terrain WGSL shader failed `vane-shader-guard` validation.
    #[error("terrain shader guard violation: {0}")]
    ShaderGuard(String),
    /// Underlying `oxijolt` physics terrain collider sync failure.
    #[error("terrain physics error: {0}")]
    Physics(#[from] vane_physics::PhysicsError),
}

/// Validates all `vane-terrain` WGSL shaders (`terrain_cdlod.wgsl`, `erosion.wgsl`,
/// `foliage_wind.wgsl`) through `vane-shader-guard`.
///
/// # Errors
/// Returns [`TerrainError::ShaderGuard`] if any shader fails `naga` parse or loop bounds.
pub fn validate_terrain_shaders() -> Result<(), TerrainError> {
    validate_untrusted_shader(TERRAIN_CDLOD_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| TerrainError::ShaderGuard(format!("terrain_cdlod.wgsl: {err}")))?;
    validate_untrusted_shader(EROSION_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| TerrainError::ShaderGuard(format!("erosion.wgsl: {err}")))?;
    validate_untrusted_shader(FOLIAGE_WIND_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| TerrainError::ShaderGuard(format!("foliage_wind.wgsl: {err}")))?;
    Ok(())
}

/// Unified Bevy plugin registering `vane-terrain` subsystems (`VaneVfxPlugin`,
/// `VaneNavmeshPlugin`, `VaneBlenderBridgePlugin`).
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneTerrainPlugin;

impl Plugin for VaneTerrainPlugin {
    fn build(&self, app: &mut App) {
        if let Err(err) = validate_terrain_shaders() {
            tracing::error!("vane-terrain WGSL shader guard check failed: {err}");
        }
        app.add_plugins((VaneVfxPlugin, VaneNavmeshPlugin, VaneBlenderBridgePlugin));
    }
}
