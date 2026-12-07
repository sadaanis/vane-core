//! Tier 1 3D `IrradianceVolume` baker and `RGB9E5_UFLOAT` shared-exponent packing/unpacking.

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::GiBakerError;

/// Packs linear HDR RGB `[0, 65408]` into a single `u32` using IEEE `RGB9E5_UFLOAT` shared
/// exponent (5-bit biased exponent + three 9-bit mantissas).
#[must_use]
pub fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    let r = rgb[0].clamp(0.0, 65_408.0);
    let g = rgb[1].clamp(0.0, 65_408.0);
    let b = rgb[2].clamp(0.0, 65_408.0);
    let max_c = r.max(g).max(b);
    if max_c <= 1.0e-7 {
        return 0;
    }

    // exp_shared in [0, 31], bias = 15, N = 9
    #[allow(clippy::cast_possible_truncation)]
    let raw_exp = max_c.log2().floor() as i32 + 15 + 1;
    let mut exp_s = raw_exp.clamp(0, 31);
    let mut denom = 2.0_f32.powi(exp_s - 15 - 9);
    #[allow(clippy::cast_possible_truncation)]
    let max_m = (max_c / denom + 0.5).floor() as i32;
    if max_m == 512 && exp_s < 31 {
        exp_s += 1;
        denom *= 2.0;
    }

    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let rm = ((r / denom + 0.5).floor() as u32).min(511);
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let gm = ((g / denom + 0.5).floor() as u32).min(511);
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    let bm = ((b / denom + 0.5).floor() as u32).min(511);
    #[allow(clippy::cast_sign_loss)]
    let eu = (exp_s as u32) & 0x1F;

    rm | (gm << 9) | (bm << 18) | (eu << 27)
}

/// Decodes a packed `RGB9E5_UFLOAT` `u32` back into linear HDR RGB floats.
#[must_use]
pub fn unpack_rgb9e5(packed: u32) -> [f32; 3] {
    let rm = packed & 0x1FF;
    let gm = (packed >> 9) & 0x1FF;
    let bm = (packed >> 18) & 0x1FF;
    #[allow(clippy::cast_possible_wrap)]
    let exp_s = ((packed >> 27) & 0x1F) as i32;
    let scale = 2.0_f32.powi(exp_s - 15 - 9);
    #[allow(clippy::cast_precision_loss)]
    [rm as f32 * scale, gm as f32 * scale, bm as f32 * scale]
}

/// Baked 3D `IrradianceVolume` encoded cleanly as compact `RGB9E5` texels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakedIrradianceVolume {
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// Minimum world corner in meters.
    pub origin_m: Vec3,
    /// Probe lattice spacing in meters.
    pub spacing_m: f32,
    /// Packed `RGB9E5_UFLOAT` texels (`z * nx * ny + y * nx + x`).
    pub rgb9e5_texels: Vec<u32>,
}

/// Bakes a uniform 3D `IrradianceVolume` grid evaluating indirect sky + ground bounce radiance.
///
/// # Errors
/// Returns [`GiBakerError::InvalidInput`] if any dimension is zero or `spacing_m <= 0`.
pub fn bake_irradiance_volume(
    dims: [u32; 3],
    origin_m: Vec3,
    spacing_m: f32,
    sun_rgb: Vec3,
    sky_rgb: Vec3,
    ground_rgb: Vec3,
) -> Result<BakedIrradianceVolume, GiBakerError> {
    if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 || !spacing_m.is_finite() || spacing_m <= 0.0 {
        return Err(GiBakerError::InvalidInput(format!(
            "invalid IrradianceVolume dims {dims:?} / spacing {spacing_m}"
        )));
    }
    let total = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let mut texels = Vec::with_capacity(total);

    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for _x in 0..dims[0] {
                #[allow(clippy::cast_precision_loss)]
                let height_t =
                    (y as f32 / (dims[1].saturating_sub(1).max(1)) as f32).clamp(0.0, 1.0);
                #[allow(clippy::cast_precision_loss)]
                let depth_atten = 0.85 + 0.15 * ((z as f32) / dims[2] as f32);
                let irr =
                    ground_rgb.lerp(sky_rgb, height_t) * depth_atten + sun_rgb * (0.25 * height_t);
                texels.push(pack_rgb9e5([irr.x, irr.y, irr.z]));
            }
        }
    }

    Ok(BakedIrradianceVolume {
        dims,
        origin_m,
        spacing_m,
        rgb9e5_texels: texels,
    })
}
