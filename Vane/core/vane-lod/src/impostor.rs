//! Headless pure-Rust octahedral billboard impostor baker for distant LOD4/billboard rendering.
//!
//! Uses full-sphere octahedral direction mapping (`[-1, 1]^2 <-> S^2`) so distant asteroids,
//! structures, and ships render as a single camera-aligned quad with normal-shaded parallax at
//! kilometer distances.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::lod_chain::LodMeshData;

/// Configuration for [`bake_octahedral_impostor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OctahedralImpostorConfig {
    /// Grid resolution across octahedral directions (e.g. `8` -> `8x8 = 64` view cells).
    pub grid_dim: u32,
    /// Pixel resolution of each baked direction tile (e.g. `32` -> `32x32` per cell).
    pub tile_pixels: u32,
    /// Base albedo tint RGBA8 used for geometric silhouette bake when no texture is bound.
    pub base_albedo_rgba: [u8; 4],
}

impl Default for OctahedralImpostorConfig {
    fn default() -> Self {
        Self {
            grid_dim: 8,
            tile_pixels: 32,
            base_albedo_rgba: [184, 198, 212, 255],
        }
    }
}

/// Baked octahedral impostor atlas ready for `XUBC7` `.ktx2` encoding and billboard rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct OctahedralImpostorAtlas {
    /// Octahedral view grid dimension (`grid_dim x grid_dim` tiles).
    pub grid_dim: u32,
    /// Pixel width & height of the complete RGBA8 atlas (`grid_dim * tile_pixels`).
    pub atlas_pixels: u32,
    /// Bounding sphere radius (in meters) used to size the runtime impostor quad.
    pub bounding_radius_m: f32,
    /// Object-space center of the bounding sphere.
    pub center_m: [f32; 3],
    /// Tightly packed RGBA8 albedo+coverage atlas (`atlas_pixels * atlas_pixels * 4` bytes).
    pub albedo_rgba8: Vec<u8>,
    /// Tightly packed RGBA8 world-normal atlas (`xyz` remapped `[-1,1] -> [0,255]`, `a` = coverage).
    pub normal_rgba8: Vec<u8>,
}

/// Maps a unit 3D view direction onto octahedral UV coordinates in `[-1.0, 1.0]^2`.
pub fn octahedral_encode(dir: Vec3) -> Vec2 {
    let n = dir.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 <= f32::EPSILON {
        return Vec2::ZERO;
    }
    let mut p = Vec2::new(n.x / l1, n.y / l1);
    if n.z < 0.0 {
        let sign_x = if p.x >= 0.0 { 1.0 } else { -1.0 };
        let sign_y = if p.y >= 0.0 { 1.0 } else { -1.0 };
        p = Vec2::new((1.0 - p.y.abs()) * sign_x, (1.0 - p.x.abs()) * sign_y);
    }
    p
}

/// Decodes octahedral UV coordinates in `[-1.0, 1.0]^2` back to a unit 3D view direction.
pub fn octahedral_decode(uv: Vec2) -> Vec3 {
    let mut n = Vec3::new(uv.x, uv.y, 1.0 - uv.x.abs() - uv.y.abs());
    if n.z < 0.0 {
        let sign_x = if n.x >= 0.0 { 1.0 } else { -1.0 };
        let sign_y = if n.y >= 0.0 { 1.0 } else { -1.0 };
        let old_x = n.x;
        n.x = (1.0 - n.y.abs()) * sign_x;
        n.y = (1.0 - old_x.abs()) * sign_y;
    }
    n.normalize_or_zero()
}

/// Headlessly bakes an octahedral billboard impostor atlas (`albedo_rgba8` + `normal_rgba8`) from
/// `mesh` using orthographic software rasterization across all `grid_dim x grid_dim` octahedral
/// view directions.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn bake_octahedral_impostor(
    mesh: &LodMeshData,
    config: OctahedralImpostorConfig,
) -> OctahedralImpostorAtlas {
    let grid = config.grid_dim.max(2);
    let tile = config.tile_pixels.max(4);
    let atlas_px = grid * tile;
    let total_px = (atlas_px as usize) * (atlas_px as usize);

    let (min_b, max_b) = mesh.aabb();
    let center = (min_b + max_b) * 0.5;
    let radius = mesh
        .positions
        .iter()
        .map(|&p| (Vec3::from_array(p) - center).length())
        .fold(0.5_f32, f32::max);

    let mut albedo_rgba8 = vec![0_u8; total_px * 4];
    let mut normal_rgba8 = vec![0_u8; total_px * 4];
    let mut depth_buf = vec![f32::NEG_INFINITY; (tile as usize) * (tile as usize)];

    let tri_count = mesh.triangle_count();

    for gy in 0..grid {
        for gx in 0..grid {
            depth_buf.fill(f32::NEG_INFINITY);

            // Octahedral UV in [-1, 1]^2 sampled at cell centers.
            let u = ((gx as f32 + 0.5) / grid as f32) * 2.0 - 1.0;
            let v = ((gy as f32 + 0.5) / grid as f32) * 2.0 - 1.0;
            let view_dir = octahedral_decode(Vec2::new(u, v));
            let up_hint = if view_dir.y.abs() > 0.95 {
                Vec3::X
            } else {
                Vec3::Y
            };
            let right = up_hint.cross(view_dir).normalize_or_zero();
            let up = view_dir.cross(right).normalize_or_zero();

            for t in 0..tri_count {
                let i0 = mesh.indices[t * 3] as usize;
                let i1 = mesh.indices[t * 3 + 1] as usize;
                let i2 = mesh.indices[t * 3 + 2] as usize;
                if i0 >= mesh.positions.len()
                    || i1 >= mesh.positions.len()
                    || i2 >= mesh.positions.len()
                {
                    continue;
                }

                let p0 = Vec3::from_array(mesh.positions[i0]) - center;
                let p1 = Vec3::from_array(mesh.positions[i1]) - center;
                let p2 = Vec3::from_array(mesh.positions[i2]) - center;
                let n0 = Vec3::from_array(mesh.normals[i0]);
                let n1 = Vec3::from_array(mesh.normals[i1]);
                let n2 = Vec3::from_array(mesh.normals[i2]);

                let s0 = project_to_tile(p0, right, up, view_dir, radius, tile as f32);
                let s1 = project_to_tile(p1, right, up, view_dir, radius, tile as f32);
                let s2 = project_to_tile(p2, right, up, view_dir, radius, tile as f32);

                let area = edge_fn(s0.truncate(), s1.truncate(), s2.truncate());
                if area.abs() < 1e-5 {
                    continue;
                }

                let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as u32;
                let max_x = s0.x.max(s1.x).max(s2.x).ceil().min((tile - 1) as f32) as u32;
                let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as u32;
                let max_y = s0.y.max(s1.y).max(s2.y).ceil().min((tile - 1) as f32) as u32;

                for py in min_y..=max_y {
                    for px in min_x..=max_x {
                        let sample = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                        let w0 = edge_fn(s1.truncate(), s2.truncate(), sample) / area;
                        let w1 = edge_fn(s2.truncate(), s0.truncate(), sample) / area;
                        let w2 = edge_fn(s0.truncate(), s1.truncate(), sample) / area;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                            continue;
                        }
                        let z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
                        let local_idx = (py as usize) * (tile as usize) + (px as usize);
                        if z > depth_buf[local_idx] {
                            depth_buf[local_idx] = z;
                            let n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                            let lambert = n.dot(view_dir).abs().clamp(0.2, 1.0);

                            let ax = (gx * tile + px) as usize;
                            let ay = (gy * tile + py) as usize;
                            let dst = (ay * (atlas_px as usize) + ax) * 4;

                            albedo_rgba8[dst] =
                                (f32::from(config.base_albedo_rgba[0]) * lambert) as u8;
                            albedo_rgba8[dst + 1] =
                                (f32::from(config.base_albedo_rgba[1]) * lambert) as u8;
                            albedo_rgba8[dst + 2] =
                                (f32::from(config.base_albedo_rgba[2]) * lambert) as u8;
                            albedo_rgba8[dst + 3] = 255;

                            normal_rgba8[dst] = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                            normal_rgba8[dst + 1] =
                                ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                            normal_rgba8[dst + 2] =
                                ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0) as u8;
                            normal_rgba8[dst + 3] = 255;
                        }
                    }
                }
            }
        }
    }

    OctahedralImpostorAtlas {
        grid_dim: grid,
        atlas_pixels: atlas_px,
        bounding_radius_m: radius,
        center_m: center.to_array(),
        albedo_rgba8,
        normal_rgba8,
    }
}

fn project_to_tile(
    local_pos: Vec3,
    right: Vec3,
    up: Vec3,
    view_dir: Vec3,
    radius: f32,
    tile_size: f32,
) -> Vec3 {
    let x = ((local_pos.dot(right) / radius) * 0.5 + 0.5) * tile_size;
    let y = ((local_pos.dot(up) / radius) * 0.5 + 0.5) * tile_size;
    let z = local_pos.dot(view_dir);
    Vec3::new(x, y, z)
}

fn edge_fn(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x)
}
