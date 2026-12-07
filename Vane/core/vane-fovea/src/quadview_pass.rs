//! Quadview foveal inset & peripheral viewport layout computation.

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use serde::{Deserialize, Serialize};

/// Configuration for two-viewport quadview rendering (`1:1` foveal inset + coarse periphery).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuadviewPassConfig {
    /// Half-angle of the full-resolution foveal inset in degrees (default `20°`).
    pub inset_half_angle_deg: f32,
    /// Peripheral target downsample scale (e.g. `0.5` for quarter pixel count).
    pub periphery_resolution_scale: f32,
    /// UV feather transition width at the inset border.
    pub feather_uv: f32,
}

impl Default for QuadviewPassConfig {
    fn default() -> Self {
        Self {
            inset_half_angle_deg: 20.0,
            periphery_resolution_scale: 0.5,
            feather_uv: 0.035,
        }
    }
}

/// GPU-ready uniform buffer matching `shaders/fovea_composite.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct QuadviewCompositeUniforms {
    /// Output framebuffer size `[width, height]`.
    pub viewport_px: [u32; 2],
    /// Normalized bottom-left inset corner in `[0, 1]^2`.
    pub inset_min_uv: [f32; 2],
    /// Normalized top-right inset corner in `[0, 1]^2`.
    pub inset_max_uv: [f32; 2],
    /// Feather band width in UV units.
    pub feather_uv: f32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: [u32; 2],
}

/// Computes normalized inset bounds centered around `gaze_uv` for `full_fov_deg`.
#[must_use]
pub fn compute_foveal_inset_uniforms(
    config: &QuadviewPassConfig,
    viewport_px: [u32; 2],
    gaze_uv: Vec2,
    full_fov_deg: f32,
) -> QuadviewCompositeUniforms {
    let half_span = (config.inset_half_angle_deg / full_fov_deg.max(30.0)).clamp(0.10, 0.45);
    let min_uv = Vec2::new(
        (gaze_uv.x - half_span).clamp(0.0, 1.0 - half_span),
        (gaze_uv.y - half_span).clamp(0.0, 1.0 - half_span),
    );
    let max_uv = Vec2::new(
        (gaze_uv.x + half_span).clamp(half_span, 1.0),
        (gaze_uv.y + half_span).clamp(half_span, 1.0),
    );
    QuadviewCompositeUniforms {
        viewport_px,
        inset_min_uv: min_uv.to_array(),
        inset_max_uv: max_uv.to_array(),
        feather_uv: config.feather_uv.max(0.002),
        pad0: 0,
        pad1: [0, 0],
    }
}
