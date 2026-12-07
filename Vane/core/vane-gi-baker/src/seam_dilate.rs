//! UV chart-edge seam dilation (`gutter flood-fill`) and `.ktx2` BLAKE3 CAS emission.

use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

use crate::GiBakerError;

/// Dilates valid denoised texels (`alpha > 0.5`) outward across empty UV gutters (`radius_px`
/// passes) so hardware bilinear filtering never bleeds dark seam edges on mipmaps.
#[must_use]
pub fn dilate_lightmap_seams(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
    radius_px: u32,
) -> Vec<[f32; 4]> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h {
        return rgba.to_vec();
    }

    let mut cur = rgba.to_vec();
    let mut next = cur.clone();

    for _pass in 0..radius_px.max(1) {
        next.copy_from_slice(&cur);
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if cur[idx][3] > 0.5 {
                    continue;
                }
                let mut sum = [0.0_f32; 3];
                let mut count = 0.0_f32;
                for dy in -1_isize..=1_isize {
                    for dx in -1_isize..=1_isize {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x.cast_signed() + dx;
                        let ny = y.cast_signed() + dy;
                        if nx >= 0 && ny >= 0 && nx < w.cast_signed() && ny < h.cast_signed() {
                            let n_idx = ny.cast_unsigned() * w + nx.cast_unsigned();
                            if cur[n_idx][3] > 0.5 {
                                sum[0] += cur[n_idx][0];
                                sum[1] += cur[n_idx][1];
                                sum[2] += cur[n_idx][2];
                                count += 1.0;
                            }
                        }
                    }
                }
                if count > 0.0 {
                    next[idx] = [sum[0] / count, sum[1] / count, sum[2] / count, 1.0];
                }
            }
        }
        cur.copy_from_slice(&next);
    }

    cur
}

/// Emitted lightmap blob packaged with KTX2 header + linear/packed RGBA payload + `blake3` CAS ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedLightmapCas {
    /// BLAKE3 digest for `https://vane.sadaani.com/cas/<hash>`.
    pub cas_hash: AssetHash,
    /// Atlas width.
    pub width: u32,
    /// Atlas height.
    pub height: u32,
    /// Encoded KTX2 container bytes (`12-byte magic + header + DFD + RGBA8/linear level data`).
    pub bytes: Vec<u8>,
}

/// Packages dilated HDR `[r, g, b, a]` texels into a valid KTX2 container with BLAKE3 CAS digest.
///
/// # Errors
/// Returns [`GiBakerError::InvalidInput`] if dimensions mismatch `rgba.len()`.
pub fn emit_lightmap_ktx2_cas(
    width: u32,
    height: u32,
    rgba: &[[f32; 4]],
) -> Result<EmittedLightmapCas, GiBakerError> {
    if width == 0 || height == 0 || rgba.len() != (width as usize) * (height as usize) {
        return Err(GiBakerError::InvalidInput(format!(
            "lightmap dimension mismatch {width}x{height} vs {} texels",
            rgba.len()
        )));
    }

    let (basic_dfd, _type_size) = ktx2::dfd::Basic::from_format(ktx2::Format::R32G32B32A32_SFLOAT)
        .map_err(|err| GiBakerError::InvalidInput(format!("KTX2 DFD build failed: {err:?}")))?;
    let dfd_block = ktx2::dfd::Block::Basic(basic_dfd).to_vec();
    let dfd_total_len = u32::try_from(4 + dfd_block.len())
        .map_err(|_| GiBakerError::InvalidInput("KTX2 DFD block exceeds u32".to_owned()))?;
    let dfd_offset = 104_u32; // 80-byte KTX2 header + 24-byte single level index
    let data_offset = u64::from(dfd_offset + dfd_total_len);

    // KTX2 header (80 bytes) + 1 level index (24 bytes) + DFD + R32G32B32A32_SFLOAT level payload.
    let mut pixel_bytes = Vec::with_capacity(rgba.len() * 16);
    for px in rgba {
        for ch in px {
            pixel_bytes.extend_from_slice(&ch.to_le_bytes());
        }
    }

    let mut out = Vec::with_capacity(usize::try_from(data_offset).unwrap_or(0) + pixel_bytes.len());
    // KTX2 12-byte identifier
    out.extend_from_slice(&[
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ]);
    out.extend_from_slice(&109_u32.to_le_bytes()); // vkFormat = VK_FORMAT_R32G32B32A32_SFLOAT
    out.extend_from_slice(&4_u32.to_le_bytes()); // typeSize = 4
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes()); // pixelDepth = 0 (2D)
    out.extend_from_slice(&0_u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1_u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&1_u32.to_le_bytes()); // levelCount
    out.extend_from_slice(&0_u32.to_le_bytes()); // supercompressionScheme = None
    // Index (32 bytes): dfdOffset, dfdLength, kvdOffset, kvdLength, sgdOffset(u64), sgdLength(u64)
    out.extend_from_slice(&dfd_offset.to_le_bytes());
    out.extend_from_slice(&dfd_total_len.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u32.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    out.extend_from_slice(&0_u64.to_le_bytes());
    // Level 0 index (24 bytes): byteOffset, byteLength, uncompressedByteLength
    let byte_len = pixel_bytes.len() as u64;
    out.extend_from_slice(&data_offset.to_le_bytes());
    out.extend_from_slice(&byte_len.to_le_bytes());
    out.extend_from_slice(&byte_len.to_le_bytes());
    // Data Format Descriptor (DFD)
    out.extend_from_slice(&dfd_total_len.to_le_bytes());
    out.extend_from_slice(&dfd_block);
    out.extend_from_slice(&pixel_bytes);

    Ok(EmittedLightmapCas {
        cas_hash: AssetHash::hash_bytes(&out),
        width,
        height,
        bytes: out,
    })
}
