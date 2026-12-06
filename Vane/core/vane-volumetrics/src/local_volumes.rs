//! Interactive HDR blackbody fire/explosions & deterministic smoke carving (`vane-local-volumes`).

use bevy::prelude::*;
use glam::Vec3;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

use crate::VolumetricsError;

/// Embedded WGSL compute shader for local froxel cooling, carving, and blackbody emission.
pub const FROXEL_SMOKE_FIRE_WGSL: &str = include_str!("shaders/froxel_smoke_fire.wgsl");

/// Validates `shaders/froxel_smoke_fire.wgsl` against `vane-shader-guard`.
///
/// # Errors
/// Returns [`VolumetricsError::ShaderGuard`] if validation fails.
pub fn validate_froxel_shader() -> Result<(), VolumetricsError> {
    validate_untrusted_shader(FROXEL_SMOKE_FIRE_WGSL, ShaderSourceKind::Wgsl)
        .map(|_| ())
        .map_err(|err| VolumetricsError::ShaderGuard(format!("froxel_smoke_fire.wgsl: {err}")))
}

/// Evaluates linear HDR Planckian blackbody emission RGB from temperature `temp_k` (Kelvin).
///
/// Temperatures below `800 K` emit `Vec3::ZERO`; intense explosion cores (`2500–4500 K`) emit
/// true scene-referred HDR luminance (`> 1.0`).
pub fn blackbody_kelvin_to_hdr_rgb(temp_k: f32) -> Vec3 {
    if temp_k < 800.0 || !temp_k.is_finite() {
        return Vec3::ZERO;
    }
    let norm = ((temp_k - 800.0) / 3_200.0).clamp(0.0, 2.5);
    let rad = norm * norm * norm * 6.5;
    let r = rad;
    let g = rad * smoothstep(0.15, 0.95, norm);
    let b = rad * smoothstep(0.55, 1.35, norm) * 0.72;
    Vec3::new(r, g, b)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Local 3D froxel simulation grid (`dims_x * dims_y * dims_z`) storing smoke & fire temperatures.
#[derive(Resource, Debug, Clone)]
pub struct LocalFroxelGrid {
    /// Grid dimensions `(nx, ny, nz)`.
    pub dims: [usize; 3],
    /// Origin corner `(x, y, z)` in world/sector coordinates.
    pub origin: Vec3,
    /// Uniform voxel cell edge size in meters.
    pub cell_size_m: f32,
    /// Smoke optical density `[0.0, ..]` per froxel.
    pub smoke_density: Vec<f32>,
    /// Blackbody gas temperature in Kelvin (`300 K` ambient).
    pub temperature_k: Vec<f32>,
    /// Linear advection velocity per froxel.
    pub velocity: Vec<Vec3>,
}

impl Default for LocalFroxelGrid {
    fn default() -> Self {
        Self::new([32, 16, 32], Vec3::new(-32.0, 0.0, -32.0), 2.0)
    }
}

impl LocalFroxelGrid {
    /// Allocates an ambient clear froxel grid.
    pub fn new(dims: [usize; 3], origin: Vec3, cell_size_m: f32) -> Self {
        let len = dims[0] * dims[1] * dims[2];
        Self {
            dims,
            origin,
            cell_size_m: cell_size_m.max(0.25),
            smoke_density: vec![0.0; len],
            temperature_k: vec![300.0; len],
            velocity: vec![Vec3::ZERO; len],
        }
    }

    fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        x + y * self.dims[0] + z * self.dims[0] * self.dims[1]
    }

    fn cell_center(&self, x: usize, y: usize, z: usize) -> Vec3 {
        #[allow(clippy::cast_precision_loss)]
        {
            self.origin
                + Vec3::new((x as f32) + 0.5, (y as f32) + 0.5, (z as f32) + 0.5) * self.cell_size_m
        }
    }

    /// Spawns a spherical HDR fire/smoke source (`vane:game/world-volumetrics/spawn-local-volume`).
    pub fn spawn_local_volume(
        &mut self,
        pos: Vec3,
        radius_m: f32,
        temperature_k: f32,
        smoke_density: f32,
        _lifetime_secs: f32,
    ) {
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return;
        }
        let r = radius_m.max(0.25);
        for z in 0..self.dims[2] {
            for y in 0..self.dims[1] {
                for x in 0..self.dims[0] {
                    let center = self.cell_center(x, y, z);
                    let dist = center.distance(pos);
                    if dist <= r {
                        let falloff = (1.0 - dist / r).powi(2);
                        let i = self.idx(x, y, z);
                        self.smoke_density[i] =
                            (self.smoke_density[i] + smoke_density.max(0.0) * falloff).min(10.0);
                        self.temperature_k[i] =
                            self.temperature_k[i].max(300.0 + (temperature_k - 300.0) * falloff);
                    }
                }
            }
        }
    }

    /// Deterministically carves a cavity through active smoke along a projectile/ship wake and
    /// displaces a subtle outer ring (`vane:game/world-volumetrics/carve-smoke-volume`).
    pub fn carve_smoke_volume(&mut self, pos: Vec3, velocity: Vec3, radius_m: f32) {
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return;
        }
        let r = radius_m.max(0.25);
        let outer = r * 1.4;
        let wake_vel = velocity.clamp_length_max(80.0);

        for z in 0..self.dims[2] {
            for y in 0..self.dims[1] {
                for x in 0..self.dims[0] {
                    let center = self.cell_center(x, y, z);
                    let dist = center.distance(pos);
                    let i = self.idx(x, y, z);
                    if dist <= r {
                        let clear_factor = 1.0 - (dist / r);
                        self.smoke_density[i] *= (1.0 - clear_factor * 0.96).max(0.01);
                        self.velocity[i] = self.velocity[i].lerp(wake_vel, 0.5);
                    } else if dist <= outer {
                        self.velocity[i] = self.velocity[i].lerp(wake_vel * 0.25, 0.25);
                    }
                }
            }
        }
    }

    /// Samples smoke density, temperature, and HDR blackbody emission at world `pos`.
    pub fn sample_at(&self, pos: Vec3) -> (f32, f32, Vec3) {
        let local = (pos - self.origin) / self.cell_size_m;
        if local.x < 0.0 || local.y < 0.0 || local.z < 0.0 {
            return (0.0, 300.0, Vec3::ZERO);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x = local.x.floor() as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y = local.y.floor() as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let z = local.z.floor() as usize;
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return (0.0, 300.0, Vec3::ZERO);
        }
        let i = self.idx(x, y, z);
        let temp = self.temperature_k[i];
        (
            self.smoke_density[i],
            temp,
            blackbody_kelvin_to_hdr_rgb(temp),
        )
    }

    /// Advances radiative fire cooling and smoke dissipation by `dt_secs`.
    pub fn step(&mut self, dt_secs: f32) {
        let dt = dt_secs.clamp(0.0, 0.25);
        for i in 0..self.smoke_density.len() {
            let temp = self.temperature_k[i];
            self.temperature_k[i] = (temp - (temp - 300.0) * (dt * 1.4).min(0.8)).max(300.0);
            self.smoke_density[i] = (self.smoke_density[i] * (1.0 - dt * 0.12)).max(0.0);
        }
    }
}
