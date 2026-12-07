//! Tier 1 6-face Reflection Probe baker & external Blender/Unity `.ktx2` importer.

use glam::Vec3;
use ktx2::Reader;
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

use crate::GiBakerError;

/// Baked 6-face linear RGBA16F cubemap reflection probe for Tier 1 GI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakedReflectionProbe {
    /// Edge resolution per cube face (`>= 4`, e.g. `16`..`128`).
    pub face_size: u32,
    /// Probe world position `(x, y, z)` in meters.
    pub position_m: Vec3,
    /// Six cube faces (`+X, -X, +Y, -Y, +Z, -Z`), each `face_size * face_size` `[r, g, b, 1.0]`.
    pub faces_rgba: [Vec<[f32; 4]>; 6],
}

/// Evaluates an analytic atmospheric sky + ground + key sun reflection probe at `position_m`.
#[must_use]
pub fn bake_reflection_probe(
    position_m: Vec3,
    face_size: u32,
    sun_dir: Vec3,
    sun_rgb: Vec3,
    sky_zenith_rgb: Vec3,
    ground_rgb: Vec3,
) -> BakedReflectionProbe {
    let sz = face_size.max(4);
    let sun_n = sun_dir.normalize_or(Vec3::Y);
    let face_dirs: [fn(f32, f32) -> Vec3; 6] = [
        |u, v| Vec3::new(1.0, -v, -u),
        |u, v| Vec3::new(-1.0, -v, u),
        |u, v| Vec3::new(u, 1.0, v),
        |u, v| Vec3::new(u, -1.0, -v),
        |u, v| Vec3::new(u, -v, 1.0),
        |u, v| Vec3::new(-u, -v, -1.0),
    ];

    let mut faces_rgba = std::array::from_fn(|_| Vec::with_capacity((sz * sz) as usize));
    for (face_idx, dir_fn) in face_dirs.iter().enumerate() {
        for py in 0..sz {
            for px in 0..sz {
                #[allow(clippy::cast_precision_loss)]
                let u = ((px as f32 + 0.5) / (sz as f32)) * 2.0 - 1.0;
                #[allow(clippy::cast_precision_loss)]
                let v = ((py as f32 + 0.5) / (sz as f32)) * 2.0 - 1.0;
                let dir = dir_fn(u, v).normalize();
                let sky_mix = dir.y.clamp(0.0, 1.0);
                let mut col = if dir.y >= 0.0 {
                    Vec3::new(0.28, 0.36, 0.48).lerp(sky_zenith_rgb, sky_mix)
                } else {
                    ground_rgb
                };
                let sun_lobe = dir.dot(sun_n).max(0.0).powf(64.0);
                col += sun_rgb * sun_lobe;
                faces_rgba[face_idx].push([col.x, col.y, col.z, 1.0]);
            }
        }
    }

    BakedReflectionProbe {
        face_size: sz,
        position_m,
        faces_rgba,
    }
}

/// Metadata extracted from an externally authored Blender/Unity `.ktx2` environment or lightmap.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalKtx2Asset {
    /// Content-addressed `blake3` digest.
    pub cas_hash: AssetHash,
    /// Pixel width.
    pub width: u32,
    /// Pixel height.
    pub height: u32,
    /// Number of mip levels.
    pub mip_count: u32,
    /// Number of layers (`6` for cubemap).
    pub layer_count: u32,
}

/// Validates and ingests an external Blender/Unity `.ktx2` blob into CAS metadata.
///
/// # Errors
/// Returns [`GiBakerError::InvalidInput`] if `bytes` is not a valid KTX2 container.
pub fn import_external_ktx2_blob(bytes: &[u8]) -> Result<ExternalKtx2Asset, GiBakerError> {
    let reader = Reader::new(bytes)
        .map_err(|err| GiBakerError::InvalidInput(format!("invalid KTX2 container: {err:?}")))?;
    let header = reader.header();
    Ok(ExternalKtx2Asset {
        cas_hash: AssetHash::hash_bytes(bytes),
        width: header.pixel_width,
        height: header.pixel_height,
        mip_count: header.level_count,
        layer_count: header.layer_count.max(header.face_count),
    })
}
