//! GPU-instanced foliage scatter, interactive wind + player bending, and horizon impostors.

use bevy::prelude::*;
use glam::{Vec2, Vec3};

use crate::clipmap::TerrainCell128;

/// Single scattered grass, shrub, or tree instance emitted for GPU instancing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoliageInstance {
    /// World-space base position on the terrain surface.
    pub position: Vec3,
    /// Random deterministic yaw angle in radians.
    pub yaw_rad: f32,
    /// Uniform instance scale factor.
    pub scale: f32,
    /// Instantaneous interactive wind + bender XZ lean vector.
    pub bend_xz: Vec2,
    /// `true` when distance exceeds `impostor_start_dist_m` (uses horizon cross-card impostor).
    pub use_impostor: bool,
}

/// Interactive spherical bender (player character, ship landing wash, vehicle).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoliageBender {
    /// World-space bender center.
    pub position: Vec3,
    /// Radius of stem deflection in meters.
    pub radius_m: f32,
    /// Push strength.
    pub strength: f32,
}

/// Rules controlling deterministic terrain scatter & LOD impostor transition.
#[derive(Resource, Debug, Clone, Copy)]
pub struct FoliageScatterConfig {
    /// World-space grid stride between candidate instances in meters.
    pub stride_m: f32,
    /// Maximum allowed terrain slope (`normal.y >= min_normal_y`).
    pub min_normal_y: f32,
    /// Distance beyond which full foliage geometry switches cleanly to cross-card impostors.
    pub impostor_start_dist_m: f32,
    /// Global wind direction & strength `(dx, dz, strength)`.
    pub wind_xz: Vec2,
    /// Wind strength magnitude.
    pub wind_strength: f32,
}

impl Default for FoliageScatterConfig {
    fn default() -> Self {
        Self {
            stride_m: 4.0,
            min_normal_y: 0.72,
            impostor_start_dist_m: 90.0,
            wind_xz: Vec2::new(0.8, 0.6).normalize(),
            wind_strength: 0.35,
        }
    }
}

/// Deterministically scatters foliage over non-hole, gentle-slope regions of `cell`, applying
/// wind, interactive `benders`, and horizon cross-card impostor flagging from `camera_pos`.
pub fn scatter_foliage_on_cell(
    cell: &TerrainCell128,
    cfg: &FoliageScatterConfig,
    camera_pos: Vec3,
    time_secs: f32,
    benders: &[FoliageBender],
    seed: u64,
) -> Vec<FoliageInstance> {
    let (ox, oz) = cell.origin_xz();
    let stride = cfg.stride_m.max(1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (128.0 / stride).floor() as usize;
    let mut out = Vec::new();

    for iz in 0..steps {
        for ix in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let lx = ((ix as f32) + 0.5) * stride;
            #[allow(clippy::cast_precision_loss)]
            let lz = ((iz as f32) + 0.5) * stride;

            // Skip cave holes.
            let spacing = cell.sample_spacing_m();
            let quads = cell.grid_res - 1;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let qx = ((lx / spacing).floor() as usize).min(quads - 1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let qz = ((lz / spacing).floor() as usize).min(quads - 1);
            if cell.hole_mask[qz * quads + qx] {
                continue;
            }

            let normal = cell.sample_normal(lx, lz);
            if normal.y < cfg.min_normal_y {
                continue;
            }

            let h = cell.sample_height(lx, lz);
            let world_p = Vec3::new(ox + lx, h, oz + lz);
            let rng_hash = hash_u64(seed, ix, iz);
            let yaw_unit = f32::from(u16::try_from(rng_hash & 0xFFFF).unwrap_or(0)) / 65_535.0;
            let scale_unit =
                f32::from(u16::try_from((rng_hash >> 16) & 0xFFFF).unwrap_or(0)) / 65_535.0;
            let yaw_rad = yaw_unit * std::f32::consts::TAU;
            let scale = 0.8 + scale_unit * 0.45;

            let phase = world_p.x * 0.27 + world_p.z * 0.31 + time_secs * 2.4;
            let gust = phase.sin() * 0.65 + (phase * 1.9).cos() * 0.35;
            let mut bend_xz = cfg.wind_xz * (cfg.wind_strength * gust);

            for bender in benders {
                let delta_xz =
                    Vec2::new(world_p.x - bender.position.x, world_p.z - bender.position.z);
                let dist = delta_xz.length();
                if dist < bender.radius_m && bender.radius_m > 0.01 {
                    let push = (1.0 - dist / bender.radius_m) * bender.strength;
                    bend_xz += delta_xz.normalize_or(Vec2::X) * push;
                }
            }

            let use_impostor = world_p.distance(camera_pos) >= cfg.impostor_start_dist_m;
            out.push(FoliageInstance {
                position: world_p,
                yaw_rad,
                scale,
                bend_xz,
                use_impostor,
            });
        }
    }
    out
}

fn hash_u64(seed: u64, x: usize, z: usize) -> u64 {
    let mut h = seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (z as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}
