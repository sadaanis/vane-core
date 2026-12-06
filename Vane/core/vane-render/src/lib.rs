//! True linear HDR color pipeline, `wgpu 30` HDR swapchain negotiation, Adobe `.cube` 3D LUT
//! grading, compute Scopes (Waveform / Parade / False Color), and 3-Tier GI ladder (`vane-render`).

pub mod color_grading;
pub mod cube_lut;
pub mod gi_ladder;
pub mod hdr_swapchain;
pub mod scopes_compute;

use bevy::prelude::*;
use thiserror::Error;

pub use color_grading::VaneColorGradingConfig;
pub use cube_lut::{CubeLut3d, CubeLutError};
pub use gi_ladder::{GiLadderConfig, GiTier};
pub use hdr_swapchain::{
    HdrOutputMode, HdrPipelineState, HdrRenderTargetPreset, NegotiatedSwapchain, WorkingColorSpace,
    agx_tonemap_sdr, hdr_peak_shoulder, hlg_oetf, linear_rec709_to_rec2020,
    linear_rec2020_to_rec709, negotiate_hdr_swapchain, pq_eotf, pq_oetf,
    probe_default_adapter_name,
};
pub use scopes_compute::{
    AGX_HDR_WGSL, GpuScopesAnalyzer, SCOPES_COMPUTE_WGSL, ScopesReport, validate_render_shaders,
};

/// Errors produced by `vane-render` LUT parsing, shader validation, or GPU compute scopes.
#[derive(Debug, Error)]
pub enum RenderError {
    /// Shader failed `vane-shader-guard` static complexity or `naga` validation.
    #[error("shader guard error: {0}")]
    ShaderGuard(String),
    /// Headless `wgpu 30.0.2` adapter/device/readback error.
    #[error("gpu render error: {0}")]
    Gpu(String),
    /// `.cube` 3D LUT parsing error.
    #[error(transparent)]
    Lut(#[from] CubeLutError),
}

/// Bevy plugin initializing HDR swapchain state, dual-path `ColorGrading`, and 3-tier GI ladder.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneRenderPlugin;

impl Plugin for VaneRenderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HdrPipelineState>()
            .init_resource::<VaneColorGradingConfig>()
            .init_resource::<GiLadderConfig>();
    }
}
