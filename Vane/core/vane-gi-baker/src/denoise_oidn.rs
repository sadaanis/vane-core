//! Intel `OpenImageDenoise 2.5.1` (`oidn`) HDR beauty + albedo/normal AOV denoising filter.

use oidn::{Device, RayTracing};

use crate::GiBakerError;

/// Denoises linear HDR `[r, g, b, alpha]` lightmap buffers with paired 3-channel float `albedo`
/// and world-space `normal` AOVs via Intel `OpenImageDenoise 2.5.1`, preserving chart `alpha` masks.
///
/// # Errors
/// Returns [`GiBakerError::Oidn`] if `OpenImageDenoise` device creation or filter execution fails,
/// or [`GiBakerError::InvalidInput`] if slice lengths mismatch `width * height`.
pub fn denoise_hdr_lightmap_with_aov(
    width: u32,
    height: u32,
    beauty_rgba: &[[f32; 4]],
    albedo_rgb: &[f32],
    normal_rgb: &[f32],
) -> Result<Vec<[f32; 4]>, GiBakerError> {
    let count = (width as usize).saturating_mul(height as usize);
    if count == 0
        || beauty_rgba.len() != count
        || albedo_rgb.len() != count * 3
        || normal_rgb.len() != count * 3
    {
        return Err(GiBakerError::InvalidInput(format!(
            "OIDN buffer length mismatch for {width}x{height}"
        )));
    }

    let mut beauty_rgb = Vec::with_capacity(count * 3);
    for px in beauty_rgba {
        beauty_rgb.push(px[0].max(0.0));
        beauty_rgb.push(px[1].max(0.0));
        beauty_rgb.push(px[2].max(0.0));
    }
    let mut out_rgb = vec![0.0_f32; count * 3];

    let device = Device::cpu()
        .map_err(|err| GiBakerError::Oidn(format!("OIDN CPU device init failed: {err:?}")))?;
    let mut filter = RayTracing::try_new(&device).map_err(|err| {
        GiBakerError::Oidn(format!("OIDN RayTracing filter init failed: {err:?}"))
    })?;
    filter
        .hdr(true)
        .clean_aux(true)
        .albedo_normal(albedo_rgb, normal_rgb)
        .image_dimensions(width as usize, height as usize)
        .filter(&beauty_rgb, &mut out_rgb)
        .map_err(|err| GiBakerError::Oidn(format!("OIDN filter failed: {err:?}")))?;

    let mut out_rgba = Vec::with_capacity(count);
    for (idx, src) in beauty_rgba.iter().enumerate() {
        out_rgba.push([
            out_rgb[idx * 3].max(0.0),
            out_rgb[idx * 3 + 1].max(0.0),
            out_rgb[idx * 3 + 2].max(0.0),
            src[3],
        ]);
    }
    Ok(out_rgba)
}
