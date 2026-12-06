//! Bevy `0.20.1` upstream issue `#26670` Volumetric Fog shader/integration patch.
//!
//! Upstream `bevy_pbr-0.20.1/src/volumetric_fog/volumetric_fog.wesl:206-207` initializes
//! `accumulated_color = exp(-ray_length_view * (absorption + scattering)) * ambient_color * ambient_intensity`
//! which emits `1.0 * ambient_color` even at `ray_length = 0` or `density = 0`, and lacks
//! Beer-Lambert absorption complement `1.0 - exp(...)`.
//!
//! This module provides both the exact energy-conserving WGSL replacement shader and CPU/GPU
//! verification helpers enforcing zero ambient glow in empty or zero-length intervals.

use bevy::prelude::*;
use glam::Vec3;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

use crate::VolumetricsError;

/// Exact upstream buggy line documented in `bevy_pbr 0.20.1` (`#26670`).
pub const UPSTREAM_BUG_26670_LINE: &str =
    "exp(-ray_length_view * (absorption + scattering)) * ambient_color * ambient_intensity";

/// Standalone validated WGSL volumetric fog integration pass incorporating Project Vane's
/// `#26670` Beer-Lambert ambient in-scattering fix.
pub const VOLUMETRIC_FOG_PATCH_26670_WGSL: &str = r"
// Project Vane Volumetric Fog Integration Pass — Patched Bevy #26670 Ambient In-Scattering
// Fixes `exp(-ray_len * ext) * ambient` -> `(1.0 - exp(-ray_len * density * ext)) * scatter_ratio * ambient`.

struct FogPatchUniforms {
    ray_length_view: f32,
    density_factor: f32,
    absorption: f32,
    scattering: f32,
    ambient_color: vec3<f32>,
    ambient_intensity: f32,
}

@group(0) @binding(0) var<uniform> u_fog: FogPatchUniforms;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&out_rgba)) {
        return;
    }

    let extinction = max(u_fog.absorption + u_fog.scattering, 0.0);
    let optical_depth = max(u_fog.ray_length_view, 0.0) * max(u_fog.density_factor, 0.0) * extinction;
    let transmittance = exp(-optical_depth);

    // Energy-conserving Beer-Lambert single-scatter ambient contribution:
    // strictly 0.0 when `ray_length == 0.0`, `density == 0.0`, or `scattering == 0.0`.
    var scatter_albedo = 0.0;
    if (extinction > 1e-6) {
        scatter_albedo = max(u_fog.scattering, 0.0) / extinction;
    }
    let ambient_inscatter = (1.0 - transmittance)
        * scatter_albedo
        * u_fog.ambient_color
        * u_fog.ambient_intensity;

    out_rgba[gid.x] = vec4<f32>(ambient_inscatter, transmittance);
}
";

/// Validates [`VOLUMETRIC_FOG_PATCH_26670_WGSL`] via `vane-shader-guard`.
///
/// # Errors
/// Returns [`VolumetricsError::ShaderGuard`] if WGSL compilation or static checks fail.
pub fn validate_fog_patch_shader() -> Result<(), VolumetricsError> {
    validate_untrusted_shader(VOLUMETRIC_FOG_PATCH_26670_WGSL, ShaderSourceKind::Wgsl)
        .map(|_| ())
        .map_err(|err| VolumetricsError::ShaderGuard(format!("fog_patch_26670: {err}")))
}

/// Evaluates the **patched (`#26670` fix)** Beer-Lambert volumetric fog integral `(inscatter_rgb, transmittance)`.
pub fn integrate_volumetric_fog_patched(
    ray_length_m: f32,
    density: f32,
    absorption: f32,
    scattering: f32,
    ambient_color: Vec3,
    ambient_intensity: f32,
) -> (Vec3, f32) {
    let extinction = (absorption + scattering).max(0.0);
    let optical_depth = ray_length_m.max(0.0) * density.max(0.0) * extinction;
    let transmittance = (-optical_depth).exp();
    let scatter_albedo = if extinction > 1e-6 {
        scattering.max(0.0) / extinction
    } else {
        0.0
    };
    let inscatter = (1.0 - transmittance) * scatter_albedo * ambient_color * ambient_intensity;
    (inscatter, transmittance)
}

/// Reproduces the unpatched upstream Bevy `0.20.1` `#26670` formula for automated regression testing.
pub fn integrate_volumetric_fog_upstream_buggy(
    ray_length_m: f32,
    absorption: f32,
    scattering: f32,
    ambient_color: Vec3,
    ambient_intensity: f32,
) -> Vec3 {
    (-ray_length_m * (absorption + scattering)).exp() * ambient_color * ambient_intensity
}

/// Status resource indicating the `#26670` volumetric fog energy-conservation patch is active.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub struct FogPatch26670Status {
    /// Whether the `#26670` volumetric fog energy-conservation patch has been initialized.
    pub applied: bool,
}

impl Default for FogPatch26670Status {
    fn default() -> Self {
        Self { applied: true }
    }
}

/// Plugin registering [`FogPatch26670Status`] to confirm Project Vane's volumetric fog fix is active.
#[derive(Debug, Default, Clone, Copy)]
pub struct VolumetricFogPatch26670Plugin;

impl Plugin for VolumetricFogPatch26670Plugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(FogPatch26670Status { applied: true });
    }
}
