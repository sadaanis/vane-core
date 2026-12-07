//! 6-Direction Anisotropic Voxel Mipmap Filter (eliminates thin-wall light leakage).

use crate::VoxelGiError;

/// Embedded WGSL compute shader for 6-face anisotropic voxel downsampling.
pub const ANISO_MIP_WGSL: &str = include_str!("shaders/aniso_mip.wgsl");

/// Cardinal direction faces for anisotropic voxel mip storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AnisoFace {
    /// Looking toward `+X` face.
    PosX = 0,
    /// Looking toward `-X` face.
    NegX = 1,
    /// Looking toward `+Y` face.
    PosY = 2,
    /// Looking toward `-Y` face.
    NegY = 3,
    /// Looking toward `+Z` face.
    PosZ = 4,
    /// Looking toward `-Z` face.
    NegZ = 5,
}

/// Downsampled 6-face anisotropic mip level produced from a higher-resolution voxel radiance grid.
#[derive(Debug, Clone)]
pub struct AnisoMipLevel {
    /// Target mip dimensions `[dx, dy, dz]`.
    pub dims: [u32; 3],
    /// Six directional face buffers (`[+X, -X, +Y, -Y, +Z, -Z]`), each `[r, g, b, alpha]`.
    pub faces: [Vec<[f32; 4]>; 6],
}

impl AnisoMipLevel {
    /// Fetches voxel `[r, g, b, alpha]` for a specific cardinal [`AnisoFace`] at `(x, y, z)`.
    #[must_use]
    pub fn fetch(&self, face: AnisoFace, x: u32, y: u32, z: u32) -> [f32; 4] {
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return [0.0; 4];
        }
        let idx = z as usize * (self.dims[0] as usize * self.dims[1] as usize)
            + y as usize * (self.dims[0] as usize)
            + x as usize;
        self.faces[face as usize][idx]
    }
}

#[inline]
fn integrate_pair(front: [f32; 4], back: [f32; 4]) -> [f32; 4] {
    let one_minus_f = (1.0 - front[3]).clamp(0.0, 1.0);
    let alpha = (front[3] + one_minus_f * back[3]).clamp(0.0, 1.0);
    [
        front[0] + one_minus_f * back[0],
        front[1] + one_minus_f * back[1],
        front[2] + one_minus_f * back[2],
        alpha,
    ]
}

#[inline]
fn fetch_clamped(dims: [u32; 3], grid: &[[f32; 4]], x: u32, y: u32, z: u32) -> [f32; 4] {
    let sx = x.min(dims[0] - 1) as usize;
    let sy = y.min(dims[1] - 1) as usize;
    let sz = z.min(dims[2] - 1) as usize;
    let nx = dims[0] as usize;
    let ny = dims[1] as usize;
    grid[sz * nx * ny + sy * nx + sx]
}

/// Filters `base_grid` (`[nx, ny, nz]`) down by `2x` into a 6-direction [`AnisoMipLevel`],
/// matching `shaders/aniso_mip.wgsl` front-to-back directional integration.
///
/// # Errors
/// Returns [`VoxelGiError::InvalidDimensions`] if `dims` contains zero or `base_grid` length mismatches.
pub fn build_aniso_mip_from_base(
    dims: [u32; 3],
    base_grid: &[[f32; 4]],
) -> Result<AnisoMipLevel, VoxelGiError> {
    let expected = (dims[0] as usize)
        .saturating_mul(dims[1] as usize)
        .saturating_mul(dims[2] as usize);
    if expected == 0 || base_grid.len() != expected {
        return Err(VoxelGiError::InvalidDimensions(format!(
            "base_grid len {} != expected {} for {dims:?}",
            base_grid.len(),
            expected
        )));
    }

    let dst_dims = [
        (dims[0] / 2).max(1),
        (dims[1] / 2).max(1),
        (dims[2] / 2).max(1),
    ];
    let dst_len = dst_dims[0] as usize * dst_dims[1] as usize * dst_dims[2] as usize;
    let mut faces = std::array::from_fn(|_| vec![[0.0_f32; 4]; dst_len]);

    for dz in 0..dst_dims[2] {
        for dy in 0..dst_dims[1] {
            for dx in 0..dst_dims[0] {
                let (bx, by, bz) = (dx * 2, dy * 2, dz * 2);
                let out_idx = dz as usize * (dst_dims[0] as usize * dst_dims[1] as usize)
                    + dy as usize * dst_dims[0] as usize
                    + dx as usize;

                for (face_idx, face_buf) in faces.iter_mut().enumerate() {
                    let mut accum = [0.0_f32; 4];
                    for u in 0..2_u32 {
                        for v in 0..2_u32 {
                            let (f, b) = match face_idx {
                                0 => (
                                    fetch_clamped(dims, base_grid, bx + 1, by + u, bz + v),
                                    fetch_clamped(dims, base_grid, bx, by + u, bz + v),
                                ),
                                1 => (
                                    fetch_clamped(dims, base_grid, bx, by + u, bz + v),
                                    fetch_clamped(dims, base_grid, bx + 1, by + u, bz + v),
                                ),
                                2 => (
                                    fetch_clamped(dims, base_grid, bx + u, by + 1, bz + v),
                                    fetch_clamped(dims, base_grid, bx + u, by, bz + v),
                                ),
                                3 => (
                                    fetch_clamped(dims, base_grid, bx + u, by, bz + v),
                                    fetch_clamped(dims, base_grid, bx + u, by + 1, bz + v),
                                ),
                                4 => (
                                    fetch_clamped(dims, base_grid, bx + u, by + v, bz + 1),
                                    fetch_clamped(dims, base_grid, bx + u, by + v, bz),
                                ),
                                _ => (
                                    fetch_clamped(dims, base_grid, bx + u, by + v, bz),
                                    fetch_clamped(dims, base_grid, bx + u, by + v, bz + 1),
                                ),
                            };
                            let pair = integrate_pair(f, b);
                            for c in 0..4 {
                                accum[c] += pair[c];
                            }
                        }
                    }
                    face_buf[out_idx] = [
                        accum[0] * 0.25,
                        accum[1] * 0.25,
                        accum[2] * 0.25,
                        accum[3] * 0.25,
                    ];
                }
            }
        }
    }

    Ok(AnisoMipLevel {
        dims: dst_dims,
        faces,
    })
}
