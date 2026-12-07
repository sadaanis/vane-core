//! Mode A Static Pre-Voxelized 3D Brick Blobs & Real-Time Direct Light Injection.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::VoxelGiError;

/// Embedded WGSL compute shader for Mode A direct light injection.
pub const INJECT_LIGHTS_WGSL: &str = include_str!("shaders/inject_lights.wgsl");

/// Pre-voxelized static 3D brick radiance/albedo blob for Tier 2A `VoxelGI`.
#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct StaticVoxelBrickBlob {
    /// Grid dimensions `[nx, ny, nz]` in voxels.
    pub dims: [u32; 3],
    /// World-space minimum corner `(x, y, z)` in meters.
    pub origin_m: [f32; 3],
    /// Uniform voxel edge size in meters.
    pub voxel_size_m: f32,
    /// Per-voxel linear `[r, g, b, opacity]` packed `z * nx * ny + y * nx + x`.
    pub albedo_opacity: Vec<[f32; 4]>,
    /// Per-voxel HDR emissive `[r, g, b, 0.0]`.
    pub emissive: Vec<[f32; 4]>,
    /// Lit radiance output `[r, g, b, opacity]` after directional light injection.
    pub radiance: Vec<[f32; 4]>,
}

impl StaticVoxelBrickBlob {
    /// Creates an empty static voxel brick blob covering `[nx, ny, nz]` voxels.
    ///
    /// # Errors
    /// Returns [`VoxelGiError::InvalidDimensions`] if any dimension is zero or `voxel_size_m <= 0`.
    pub fn new(
        dims: [u32; 3],
        origin_m: [f32; 3],
        voxel_size_m: f32,
    ) -> Result<Self, VoxelGiError> {
        if dims[0] == 0
            || dims[1] == 0
            || dims[2] == 0
            || !voxel_size_m.is_finite()
            || voxel_size_m <= 0.0
        {
            return Err(VoxelGiError::InvalidDimensions(format!(
                "invalid brick dims {dims:?} or voxel_size {voxel_size_m}"
            )));
        }
        let total = (dims[0] as usize)
            .saturating_mul(dims[1] as usize)
            .saturating_mul(dims[2] as usize);
        Ok(Self {
            dims,
            origin_m,
            voxel_size_m,
            albedo_opacity: vec![[0.0; 4]; total],
            emissive: vec![[0.0; 4]; total],
            radiance: vec![[0.0; 4]; total],
        })
    }

    #[inline]
    fn linear_idx(&self, x: u32, y: u32, z: u32) -> Option<usize> {
        if x < self.dims[0] && y < self.dims[1] && z < self.dims[2] {
            let nx = self.dims[0] as usize;
            let ny = self.dims[1] as usize;
            Some(z as usize * nx * ny + y as usize * nx + x as usize)
        } else {
            None
        }
    }

    /// Writes albedo/opacity and HDR emissive properties at voxel coordinate `(x, y, z)`.
    pub fn set_voxel(
        &mut self,
        x: u32,
        y: u32,
        z: u32,
        albedo_opacity: [f32; 4],
        emissive: [f32; 4],
    ) {
        if let Some(idx) = self.linear_idx(x, y, z) {
            self.albedo_opacity[idx] = albedo_opacity;
            self.emissive[idx] = emissive;
            self.radiance[idx] = [emissive[0], emissive[1], emissive[2], albedo_opacity[3]];
        }
    }

    /// Reads lit voxel `[r, g, b, opacity]` at `(x, y, z)`.
    #[must_use]
    pub fn get_radiance(&self, x: u32, y: u32, z: u32) -> [f32; 4] {
        self.linear_idx(x, y, z)
            .map_or([0.0; 4], |idx| self.radiance[idx])
    }

    /// Evaluates Mode A direct sun/key-light injection with 12-step shadow marching (matching `inject_lights.wgsl`).
    pub fn inject_direct_light(
        &mut self,
        light_dir: Vec3,
        light_rgb: Vec3,
        intensity: f32,
        ambient_floor: f32,
    ) {
        let dir = light_dir.normalize_or(Vec3::Y);
        for z in 0..self.dims[2] {
            for y in 0..self.dims[1] {
                for x in 0..self.dims[0] {
                    let Some(idx) = self.linear_idx(x, y, z) else {
                        continue;
                    };
                    let ao = self.albedo_opacity[idx];
                    let emit = self.emissive[idx];
                    if ao[3] <= 0.001 {
                        self.radiance[idx] = [emit[0], emit[1], emit[2], 0.0];
                        continue;
                    }

                    #[allow(clippy::cast_precision_loss)]
                    let start = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5);
                    let mut lit = 1.0_f32;
                    for s in 1_u32..13_u32 {
                        #[allow(clippy::cast_precision_loss)]
                        let sp = start + dir * (s as f32);
                        #[allow(clippy::cast_possible_truncation)]
                        let (ix, iy, iz) = (
                            sp.x.floor() as i32,
                            sp.y.floor() as i32,
                            sp.z.floor() as i32,
                        );
                        if ix < 0 || iy < 0 || iz < 0 {
                            break;
                        }
                        #[allow(clippy::cast_sign_loss)]
                        let Some(s_idx) = self.linear_idx(ix as u32, iy as u32, iz as u32) else {
                            break;
                        };
                        if self.albedo_opacity[s_idx][3] > 0.5 {
                            lit = 0.0;
                            break;
                        }
                    }

                    let scale = intensity * lit + ambient_floor;
                    self.radiance[idx] = [
                        ao[0] * light_rgb.x * scale + emit[0],
                        ao[1] * light_rgb.y * scale + emit[1],
                        ao[2] * light_rgb.z * scale + emit[2],
                        ao[3],
                    ];
                }
            }
        }
    }
}
