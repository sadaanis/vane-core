//! Project Vane Foveated Streaming & Rendering (`vane-fovea`).
//!
//! - 3-zone angular cone streaming scheduler (`0°–20°` `>= 70%`, `20°–60°` `~25%`, `> 60°` `<= 5%`)
//! - Smoothed `100–200 ms` angular-velocity lookahead predictor (`CameraAngularPredictor`)
//! - Quadview foveal inset composite + visibility-buffer periphery shading
//! - Hardware Variable Rate Shading hook implementing [`vane_traits::VrsBackend`]

pub mod cone_scheduler;
pub mod lookahead;
pub mod quadview_pass;
pub mod visbuffer_periphery;
pub mod vrs_hook;

use bevy::prelude::*;
use thiserror::Error;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

pub use cone_scheduler::{
    AngularConeScheduler, FoveaBandwidthBudget, FoveaTargetDescriptor, FoveaZone,
};
pub use lookahead::{CameraAngularPredictor, DEFAULT_LOOKAHEAD_MS};
pub use quadview_pass::{
    QuadviewCompositeUniforms, QuadviewPassConfig, compute_foveal_inset_uniforms,
};
pub use visbuffer_periphery::{VisBufferPeripheryConfig, pack_visbuffer_tag, unpack_visbuffer_tag};
pub use vrs_hook::VaneVrsBackend;

/// Embedded WGSL compute shader resolving packed peripheral visibility-buffer tags.
pub const VISBUFFER_RESOLVE_WGSL: &str = include_str!("shaders/visbuffer_resolve.wgsl");
/// Embedded WGSL compute shader blending quadview `1:1` foveal inset with coarse periphery.
pub const FOVEA_COMPOSITE_WGSL: &str = include_str!("shaders/fovea_composite.wgsl");

/// Errors returned by `vane-fovea`.
#[derive(Debug, Error)]
pub enum FoveaError {
    /// Embedded foveated shader failed `vane-shader-guard` validation.
    #[error("fovea shader guard validation failed: {0}")]
    ShaderGuard(String),
}

/// Validates all embedded `vane-fovea` WGSL compute shaders via `vane-shader-guard`.
///
/// # Errors
/// Returns [`FoveaError::ShaderGuard`] if either WGSL shader fails complexity or AST checks.
pub fn validate_fovea_shaders() -> Result<(), FoveaError> {
    for (name, src) in [
        ("visbuffer_resolve.wgsl", VISBUFFER_RESOLVE_WGSL),
        ("fovea_composite.wgsl", FOVEA_COMPOSITE_WGSL),
    ] {
        let _report = validate_untrusted_shader(src, ShaderSourceKind::Wgsl)
            .map_err(|err| FoveaError::ShaderGuard(format!("{name}: {err}")))?;
    }
    Ok(())
}

/// Bevy resource holding active foveated angular state & VRS backend configuration.
#[derive(Resource, Debug, Clone, Default)]
pub struct FoveaRuntimeState {
    /// Angular-velocity gaze lookahead tracker.
    pub predictor: CameraAngularPredictor,
    /// 3-zone angular cone scheduler.
    pub cone_scheduler: AngularConeScheduler,
    /// Quadview inset settings.
    pub quadview: QuadviewPassConfig,
    /// Visibility-buffer periphery settings.
    pub visbuffer: VisBufferPeripheryConfig,
    /// Hardware/fallback VRS backend.
    pub vrs: VaneVrsBackend,
}

/// Bevy `0.20` plugin registering [`FoveaRuntimeState`].
#[derive(Debug, Default)]
pub struct VaneFoveaPlugin;

impl Plugin for VaneFoveaPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FoveaRuntimeState>();
    }
}
