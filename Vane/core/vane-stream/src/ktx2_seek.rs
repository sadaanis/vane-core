//! `.ktx2` per-mip byte-range seek table (`ktx2_slice_offset_len_desc_std`) parser.
//!
//! Enables **split-mip progressive streaming**:
//! 1. Fetch only the tiny `.ktx2` header + level index (`<= 4 KiB`) on spawn.
//! 2. Immediately request **P0 Base Mips** (`width <= 128 && height <= 128`) as a single coalesced
//!    HTTP/3 `Range: bytes=start-end` or `iroh-blobs` byte-range read so the player spawns in
//!    `< 2.0 s`.
//! 3. Stream **P3 High-Res Mips** (`256..=4096`) asynchronously driven by camera texel density.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use vane_traits::ByteRange;

/// KTX2 fixed 80-byte file header size.
pub const KTX2_HEADER_BYTES: usize = 80;
/// KTX2 level index entry size (`byteOffset: u64`, `byteLength: u64`, `uncompressedByteLength: u64`).
pub const KTX2_LEVEL_ENTRY_BYTES: usize = 24;
/// KTX2 supercompression scheme ID for Basis Universal `XUBC7`.
pub const KTX2_SS_XUBC7: u32 = 6;
/// KTX2 supercompression scheme ID for Basis Universal `XUASTC LDR`.
pub const KTX2_SS_XUASTC_LDR: u32 = 5;
/// KTX2 supercompression scheme ID for Basis Universal `UASTC HDR 6x6i`.
pub const KTX2_SS_UASTC_HDR_6X6I: u32 = 4;

/// Default P0 spawn-critical maximum mip dimension (`128x128`).
pub const P0_BASE_MIP_MAX_DIM: u32 = 128;

/// Errors while parsing a `.ktx2` header or per-mip seek table.
#[derive(Debug, Error)]
pub enum Ktx2SeekError {
    /// Input buffer is too short to contain the KTX2 header and level index.
    #[error("ktx2 header truncated: need at least {needed} bytes, got {got}")]
    Truncated {
        /// Minimum bytes required.
        needed: usize,
        /// Bytes supplied.
        got: usize,
    },
    /// Invalid KTX2 magic identifier or corrupted metadata.
    #[error("invalid ktx2 container: {0}")]
    InvalidContainer(String),
}

/// Per-mip byte-range entry extracted from a `.ktx2` level index (and optional
/// `ktx2_slice_offset_len_desc_std` supercompression global data).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ktx2MipSeekEntry {
    /// Mip level (`0` = full resolution, `level_count - 1` = smallest mip).
    pub level: u32,
    /// Mip width in pixels.
    pub width: u32,
    /// Mip height in pixels.
    pub height: u32,
    /// Exact byte offset in the `.ktx2` blob.
    pub byte_offset: u64,
    /// Compressed byte length in the `.ktx2` blob.
    pub byte_length: u64,
    /// Uncompressed byte length (`0` for Basis supercompressed schemes).
    pub uncompressed_length: u64,
    /// Optional slice offset within level payload from `ktx2_slice_offset_len_desc_std`.
    pub std_slice_offset: Option<u32>,
    /// Optional slice length within level payload from `ktx2_slice_offset_len_desc_std`.
    pub std_slice_length: Option<u32>,
}

impl Ktx2MipSeekEntry {
    /// Converts this mip level's location into a [`ByteRange`] for HTTP/3 or `iroh-blobs` range
    /// fetching.
    pub fn byte_range(&self) -> ByteRange {
        ByteRange {
            start: self.byte_offset,
            len: self.byte_length,
        }
    }
}

/// Complete mip seek table parsed from a `.ktx2` file header prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ktx2MipSeekTable {
    /// Level 0 width in pixels.
    pub width: u32,
    /// Level 0 height in pixels.
    pub height: u32,
    /// KTX2 `supercompressionScheme` ID (`6` = `XUBC7`, `5` = `XUASTC LDR`, `0` = raw).
    pub supercompression_scheme: u32,
    /// Byte range covering header + level index + DFD + KVD + SGD (prefix required for decoding).
    pub header_and_metadata_bytes: u64,
    /// Ordered mip entries from level `0` (highest resolution) to level `N - 1` (lowest).
    pub levels: Vec<Ktx2MipSeekEntry>,
}

impl Ktx2MipSeekTable {
    /// Parses a `.ktx2` header and level index (works on either the full `.ktx2` file or just its
    /// header+SGD prefix!) using `ktx2 0.5.0` header validation plus `ktx2_slice_offset_len_desc_std`
    /// extraction.
    ///
    /// # Errors
    /// Returns [`Ktx2SeekError`] if the KTX2 magic, header, or level index is invalid or truncated.
    pub fn parse_from_prefix(prefix: &[u8]) -> Result<Self, Ktx2SeekError> {
        if prefix.len() < KTX2_HEADER_BYTES {
            return Err(Ktx2SeekError::Truncated {
                needed: KTX2_HEADER_BYTES,
                got: prefix.len(),
            });
        }

        // Validate official KTX2 header using `ktx2 0.5.0`.
        let header =
            ktx2::Header::from_bytes(prefix[..KTX2_HEADER_BYTES].try_into().map_err(|_| {
                Ktx2SeekError::InvalidContainer("header slice mismatch".to_owned())
            })?)
            .map_err(|e| Ktx2SeekError::InvalidContainer(format!("ktx2 header parse: {e:?}")))?;

        let level_count = header.level_count.max(1) as usize;
        let index_end = KTX2_HEADER_BYTES + level_count * KTX2_LEVEL_ENTRY_BYTES;
        if prefix.len() < index_end {
            return Err(Ktx2SeekError::Truncated {
                needed: index_end,
                got: prefix.len(),
            });
        }

        let scheme = read_u32_le(prefix, 44)?;

        // Parse optional `ktx2_slice_offset_len_desc_std` (12 bytes/image: u32 offset, u32 len, u32 profile)
        // when the SGD block is present within `prefix`.
        let sgd_start = usize::try_from(header.index.sgd_byte_offset).unwrap_or(usize::MAX);
        let sgd_len = usize::try_from(header.index.sgd_byte_length).unwrap_or(0);
        let is_std_slice_scheme = matches!(
            scheme,
            KTX2_SS_XUBC7 | KTX2_SS_XUASTC_LDR | KTX2_SS_UASTC_HDR_6X6I
        );
        let sgd_slice = if is_std_slice_scheme
            && sgd_len >= level_count * 12
            && sgd_start.saturating_add(sgd_len) <= prefix.len()
        {
            Some(&prefix[sgd_start..sgd_start + sgd_len])
        } else {
            None
        };

        let mut levels = Vec::with_capacity(level_count);
        let mut min_level_offset = u64::MAX;

        for lvl in 0..level_count {
            let at = KTX2_HEADER_BYTES + lvl * KTX2_LEVEL_ENTRY_BYTES;
            let byte_offset = read_u64_le(prefix, at)?;
            let byte_length = read_u64_le(prefix, at + 8)?;
            let uncompressed_length = read_u64_le(prefix, at + 16)?;
            min_level_offset = min_level_offset.min(byte_offset);

            let lvl_u32 = u32::try_from(lvl).unwrap_or(u32::MAX);
            let width = header.pixel_width.checked_shr(lvl_u32).unwrap_or(0).max(1);
            let height = header.pixel_height.checked_shr(lvl_u32).unwrap_or(0).max(1);

            let (std_slice_offset, std_slice_length) = if let Some(sgd) = sgd_slice {
                let s_at = lvl * 12;
                (
                    Some(read_u32_le(sgd, s_at)?),
                    Some(read_u32_le(sgd, s_at + 4)?),
                )
            } else {
                (None, None)
            };

            levels.push(Ktx2MipSeekEntry {
                level: lvl_u32,
                width,
                height,
                byte_offset,
                byte_length,
                uncompressed_length,
                std_slice_offset,
                std_slice_length,
            });
        }

        let header_and_metadata_bytes = if min_level_offset == u64::MAX {
            u64::try_from(index_end).unwrap_or(0)
        } else {
            min_level_offset
        };

        Ok(Self {
            width: header.pixel_width,
            height: header.pixel_height,
            supercompression_scheme: scheme,
            header_and_metadata_bytes,
            levels,
        })
    }

    /// Returns all P0 spawn-critical base mip levels (`max(width, height) <= max_base_dim`).
    /// Always includes at least the smallest mip level so spawn never blocks empty.
    pub fn p0_base_mips(&self, max_base_dim: u32) -> Vec<Ktx2MipSeekEntry> {
        let mut base: Vec<Ktx2MipSeekEntry> = self
            .levels
            .iter()
            .copied()
            .filter(|m| m.width.max(m.height) <= max_base_dim)
            .collect();
        if base.is_empty()
            && let Some(smallest) = self.levels.last().copied()
        {
            base.push(smallest);
        }
        base
    }

    /// Returns all P3 high-resolution detail mip levels (`max(width, height) > max_base_dim`).
    pub fn p3_high_res_mips(&self, max_base_dim: u32) -> Vec<Ktx2MipSeekEntry> {
        self.levels
            .iter()
            .copied()
            .filter(|m| m.width.max(m.height) > max_base_dim)
            .collect()
    }

    /// Computes a single coalesced [`ByteRange`] covering the contiguous P0 base-mip tail (KTX2
    /// stores smallest mips first in file order so the base tail is contiguous on disk/R2!).
    pub fn coalesced_p0_range(&self, max_base_dim: u32) -> Option<ByteRange> {
        let base = self.p0_base_mips(max_base_dim);
        let min_start = base.iter().map(|m| m.byte_offset).min()?;
        let max_end = base
            .iter()
            .map(|m| m.byte_offset.saturating_add(m.byte_length))
            .max()?;
        let len = max_end.checked_sub(min_start)?;
        if len == 0 {
            None
        } else {
            Some(ByteRange {
                start: min_start,
                len,
            })
        }
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, Ktx2SeekError> {
    let bytes: [u8; 4] = buf
        .get(offset..offset + 4)
        .ok_or_else(|| Ktx2SeekError::InvalidContainer("u32 out of bounds".to_owned()))?
        .try_into()
        .map_err(|_| Ktx2SeekError::InvalidContainer("u32 slice mismatch".to_owned()))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Result<u64, Ktx2SeekError> {
    let bytes: [u8; 8] = buf
        .get(offset..offset + 8)
        .ok_or_else(|| Ktx2SeekError::InvalidContainer("u64 out of bounds".to_owned()))?
        .try_into()
        .map_err(|_| Ktx2SeekError::InvalidContainer("u64 slice mismatch".to_owned()))?;
    Ok(u64::from_le_bytes(bytes))
}
