//! Split lossless asset codecs for Project Vane:
//! - Geometry: `meshopt-pure 1.3.0` vertex/index codecs + `zstd 0.14.5` trained dictionary
//!   compression + `lz4_flex` hot SSD chunk compression.
//! - Textures: pure-Rust `imgio 0.2.0` Basis Universal `XUBC7` (lossless BC7 weights) `.ktx2`
//!   encoding with full mipmaps and on-cache-write GPU transcoding (`BC7`, `ASTC 4x4`, `BC4`,
//!   `BC6H`, `RGBA8`).

use std::io::Read;

use imgio::basis::{BasisCodec, BasisEncodeOptions};
use imgio::ktx2::{self as imgio_ktx2, BasisKtx2Options, Ktx2File};
use imgio::{AstcBlock, AstcKind, Format, Surface};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Target GPU texture compression format selected on first cache write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuTranscodeTarget {
    /// Desktop Vulkan / DX12 high-quality LDR color (`BC7`).
    Bc7,
    /// Single-channel roughness/height/AO masks (`BC4`).
    Bc4,
    /// HDR skyboxes / lightmaps (`BC6H` unsigned).
    Bc6h,
    /// Mobile / Apple Silicon / ARM Vulkan (`ASTC 4x4`).
    Astc4x4,
    /// Universal uncompressed fallback (`RGBA8`).
    Rgba8,
}

impl GpuTranscodeTarget {
    /// Maps this target into its `imgio::Format` representation.
    pub fn to_imgio_format(self, srgb: bool) -> Format {
        match self {
            Self::Bc7 => {
                if srgb {
                    Format::Bc7Srgb
                } else {
                    Format::Bc7Unorm
                }
            }
            Self::Bc4 => Format::Bc4Unorm,
            Self::Bc6h => Format::Bc6hUfloat,
            Self::Astc4x4 => Format::Astc(
                AstcBlock::B4x4,
                if srgb {
                    AstcKind::Srgb
                } else {
                    AstcKind::Unorm
                },
            ),
            Self::Rgba8 => {
                if srgb {
                    Format::Rgba8Srgb
                } else {
                    Format::Rgba8Unorm
                }
            }
        }
    }
}

/// Errors produced by split lossless mesh and texture codecs.
#[derive(Debug, Error)]
pub enum CodecError {
    /// Meshoptimizer encoding or decoding error.
    #[error("meshopt codec error: {0}")]
    Meshopt(String),
    /// Zstd compression, decompression, or dictionary training failure.
    #[error("zstd codec error: {0}")]
    Zstd(String),
    /// LZ4 hot chunk codec error.
    #[error("lz4 codec error: {0}")]
    Lz4(String),
    /// KTX2 / Basis Universal `XUBC7` encoding or transcoding error.
    #[error("texture codec error: {0}")]
    Texture(String),
    /// Invalid vertex stride or buffer length.
    #[error("invalid codec input: {0}")]
    InvalidInput(String),
}

/// Wire-packed lossless mesh payload produced by [`encode_mesh_payload`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodedMeshPayload {
    /// Number of vertices in the vertex buffer.
    pub vertex_count: u32,
    /// Byte stride of one vertex (`4..=256`, multiple of 4).
    pub vertex_stride: u32,
    /// Number of triangle indices (`3 * triangle_count`).
    pub index_count: u32,
    /// `meshopt-pure` vertex-codec bytes (optionally Zstd-compressed with a dictionary).
    pub vertex_stream: Vec<u8>,
    /// `meshopt-pure` index-codec bytes (optionally Zstd-compressed with a dictionary).
    pub index_stream: Vec<u8>,
    /// True if `vertex_stream` and `index_stream` are wrapped in Zstd.
    pub zstd_wrapped: bool,
}

/// Decoded lossless mesh geometry restored from [`EncodedMeshPayload`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedMeshPayload {
    /// Exact vertex buffer bytes (`vertex_count * vertex_stride`).
    pub vertices: Vec<u8>,
    /// Exact triangle index buffer (`u32`).
    pub indices: Vec<u32>,
}

/// Trains a Zstd compression dictionary across a representative corpus of mesh or chunk samples.
///
/// # Errors
/// Returns [`CodecError::Zstd`] if `samples` are empty or dictionary training fails.
pub fn train_zstd_dictionary(
    samples: &[&[u8]],
    max_dict_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    if samples.is_empty() {
        return Err(CodecError::InvalidInput(
            "cannot train zstd dictionary from zero samples".to_owned(),
        ));
    }
    zstd::dict::from_samples(samples, max_dict_bytes)
        .map_err(|e| CodecError::Zstd(format!("train dictionary: {e}")))
}

/// Compresses `payload` with Zstd, optionally using a trained dictionary.
///
/// # Errors
/// Returns [`CodecError::Zstd`] on encoder failure.
pub fn zstd_compress(
    payload: &[u8],
    level: i32,
    dictionary: Option<&[u8]>,
) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    if let Some(dict) = dictionary {
        let mut enc = zstd::stream::Encoder::with_dictionary(&mut out, level, dict)
            .map_err(|e| CodecError::Zstd(format!("create dict encoder: {e}")))?;
        std::io::Write::write_all(&mut enc, payload)
            .map_err(|e| CodecError::Zstd(format!("write dict payload: {e}")))?;
        enc.finish()
            .map_err(|e| CodecError::Zstd(format!("finish dict encoder: {e}")))?;
    } else {
        let mut enc = zstd::stream::Encoder::new(&mut out, level)
            .map_err(|e| CodecError::Zstd(format!("create encoder: {e}")))?;
        std::io::Write::write_all(&mut enc, payload)
            .map_err(|e| CodecError::Zstd(format!("write payload: {e}")))?;
        enc.finish()
            .map_err(|e| CodecError::Zstd(format!("finish encoder: {e}")))?;
    }
    Ok(out)
}

/// Decompresses a Zstd payload, optionally using the same trained dictionary.
///
/// # Errors
/// Returns [`CodecError::Zstd`] on corrupted input or dictionary mismatch.
pub fn zstd_decompress(payload: &[u8], dictionary: Option<&[u8]>) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    if let Some(dict) = dictionary {
        let mut dec = zstd::stream::Decoder::with_dictionary(payload, dict)
            .map_err(|e| CodecError::Zstd(format!("create dict decoder: {e}")))?;
        dec.read_to_end(&mut out)
            .map_err(|e| CodecError::Zstd(format!("read dict payload: {e}")))?;
    } else {
        let mut dec = zstd::stream::Decoder::new(payload)
            .map_err(|e| CodecError::Zstd(format!("create decoder: {e}")))?;
        dec.read_to_end(&mut out)
            .map_err(|e| CodecError::Zstd(format!("read payload: {e}")))?;
    }
    Ok(out)
}

/// Compresses a hot SSD chunk using `lz4_flex` with a prepended uncompressed length header.
pub fn lz4_compress_chunk(raw: &[u8]) -> Vec<u8> {
    lz4_flex::compress_prepend_size(raw)
}

/// Decompresses a hot SSD chunk previously packed by [`lz4_compress_chunk`].
///
/// # Errors
/// Returns [`CodecError::Lz4`] if the chunk header or LZ4 stream is corrupt.
pub fn lz4_decompress_chunk(packed: &[u8]) -> Result<Vec<u8>, CodecError> {
    lz4_flex::decompress_size_prepended(packed)
        .map_err(|e| CodecError::Lz4(format!("decompress chunk: {e}")))
}

/// Encodes raw vertex and triangle-index buffers losslessly via `meshopt-pure 1.3.0`, optionally
/// applying Zstd supercompression with a trained dictionary.
///
/// # Errors
/// Returns [`CodecError::InvalidInput`], [`CodecError::Meshopt`], or [`CodecError::Zstd`].
pub fn encode_mesh_payload(
    vertices: &[u8],
    vertex_stride: usize,
    indices: &[u32],
    zstd_level: Option<i32>,
    zstd_dict: Option<&[u8]>,
) -> Result<EncodedMeshPayload, CodecError> {
    if vertex_stride == 0 || !vertex_stride.is_multiple_of(4) || vertex_stride > 256 {
        return Err(CodecError::InvalidInput(format!(
            "vertex_stride must be a multiple of 4 in 4..=256, got {vertex_stride}"
        )));
    }
    if !vertices.len().is_multiple_of(vertex_stride) {
        return Err(CodecError::InvalidInput(format!(
            "vertex buffer len {} not divisible by stride {vertex_stride}",
            vertices.len()
        )));
    }
    if !indices.len().is_multiple_of(3) {
        return Err(CodecError::InvalidInput(format!(
            "index count {} must be a multiple of 3",
            indices.len()
        )));
    }

    let vertex_count = vertices.len() / vertex_stride;
    let index_count = indices.len();

    let v_bound = meshoptimizer::encode_vertex_buffer_bound(vertex_count, vertex_stride)
        .map_err(|e| CodecError::Meshopt(format!("vertex bound: {e:?}")))?;
    let mut v_buf = vec![0_u8; v_bound];
    let v_len = meshoptimizer::encode_vertex_buffer(
        &mut v_buf,
        v_bound,
        vertices,
        vertex_count,
        vertex_stride,
    )
    .map_err(|e| CodecError::Meshopt(format!("encode vertices: {e:?}")))?;
    v_buf.truncate(v_len);

    let i_bound = meshoptimizer::encode_index_buffer_bound(index_count, vertex_count)
        .map_err(|e| CodecError::Meshopt(format!("index bound: {e:?}")))?;
    let mut i_buf = vec![0_u8; i_bound];
    let i_len = meshoptimizer::encode_index_buffer(&mut i_buf, i_bound, indices, index_count)
        .map_err(|e| CodecError::Meshopt(format!("encode indices: {e:?}")))?;
    i_buf.truncate(i_len);

    let (vertex_stream, index_stream, zstd_wrapped) = if let Some(level) = zstd_level {
        (
            zstd_compress(&v_buf, level, zstd_dict)?,
            zstd_compress(&i_buf, level, zstd_dict)?,
            true,
        )
    } else {
        (v_buf, i_buf, false)
    };

    Ok(EncodedMeshPayload {
        vertex_count: u32::try_from(vertex_count)
            .map_err(|_| CodecError::InvalidInput("vertex_count exceeds u32".to_owned()))?,
        vertex_stride: u32::try_from(vertex_stride)
            .map_err(|_| CodecError::InvalidInput("vertex_stride exceeds u32".to_owned()))?,
        index_count: u32::try_from(index_count)
            .map_err(|_| CodecError::InvalidInput("index_count exceeds u32".to_owned()))?,
        vertex_stream,
        index_stream,
        zstd_wrapped,
    })
}

/// Decodes a lossless [`EncodedMeshPayload`] back into exact vertex and index buffers.
///
/// # Errors
/// Returns [`CodecError::Zstd`] or [`CodecError::Meshopt`] if the streams are corrupt.
pub fn decode_mesh_payload(
    encoded: &EncodedMeshPayload,
    zstd_dict: Option<&[u8]>,
) -> Result<DecodedMeshPayload, CodecError> {
    let (v_raw, i_raw) = if encoded.zstd_wrapped {
        (
            zstd_decompress(&encoded.vertex_stream, zstd_dict)?,
            zstd_decompress(&encoded.index_stream, zstd_dict)?,
        )
    } else {
        (encoded.vertex_stream.clone(), encoded.index_stream.clone())
    };

    let vertex_count = encoded.vertex_count as usize;
    let vertex_stride = encoded.vertex_stride as usize;
    let index_count = encoded.index_count as usize;

    let mut vertices = vec![0_u8; vertex_count * vertex_stride];
    meshoptimizer::decode_vertex_buffer(
        &mut vertices,
        vertex_count,
        vertex_stride,
        &v_raw,
        v_raw.len(),
    )
    .map_err(|e| CodecError::Meshopt(format!("decode vertices: {e:?}")))?;

    let mut indices = vec![0_u32; index_count];
    meshoptimizer::decode_index_buffer(&mut indices, index_count, &i_raw, i_raw.len())
        .map_err(|e| CodecError::Meshopt(format!("decode indices: {e:?}")))?;

    Ok(DecodedMeshPayload { vertices, indices })
}

/// Encodes an RGBA8 image into a Basis Universal **`XUBC7`** block-lossless `.ktx2` texture
/// container (`xubc7_quality = 100`, lossless BC7 weights) with optional full mipmap generation.
///
/// # Errors
/// Returns [`CodecError::Texture`] if dimensions or pixel data are invalid or encoding fails.
pub fn encode_xubc7_ktx2(
    width: u32,
    height: u32,
    rgba8: &[u8],
    srgb: bool,
    generate_mipmaps: bool,
) -> Result<Vec<u8>, CodecError> {
    let fmt = if srgb {
        Format::Rgba8Srgb
    } else {
        Format::Rgba8Unorm
    };
    let surface = Surface::new(fmt, width, height, rgba8)
        .map_err(|e| CodecError::Texture(format!("wrap rgba8 surface: {e}")))?;

    let opts = BasisEncodeOptions {
        codec: BasisCodec::Xubc7,
        srgb,
        mipmaps: generate_mipmaps,
        xubc7_quality: 100, // Block-lossless BC7 weights per Project Vane spec.
        xubc7_effort: 1,    // Fast high-quality encoding; Studio builds can raise to 3..=6.
        threads: 1,
        ..BasisEncodeOptions::default()
    };
    let ktx2_opts = BasisKtx2Options::default();

    let buf = imgio_ktx2::encode_basis(&[surface], &opts, &ktx2_opts)
        .map_err(|e| CodecError::Texture(format!("encode XUBC7 ktx2: {e}")))?;
    Ok(buf.to_vec())
}

/// Transcodes a single mip `level` from a Basis Universal (`.ktx2`, including `XUBC7` / `XUASTC` /
/// `UASTC`) container into a native GPU block format (`BC7`, `ASTC 4x4`, `BC4`, `BC6H`, or `RGBA8`).
///
/// # Errors
/// Returns [`CodecError::Texture`] if parsing fails, the target format is unsupported, or decoding
/// encounters corrupt data.
pub fn transcode_ktx2_mip(
    ktx2_bytes: &[u8],
    level: u32,
    target: GpuTranscodeTarget,
) -> Result<TranscodedMipLevel, CodecError> {
    let file =
        Ktx2File::parse(ktx2_bytes).map_err(|e| CodecError::Texture(format!("parse ktx2: {e}")))?;
    let srgb = file.is_srgb();
    let fmt = target.to_imgio_format(srgb);
    if !file.can_transcode_to(fmt) {
        return Err(CodecError::Texture(format!(
            "ktx2 payload cannot transcode to {target:?} ({fmt:?})"
        )));
    }
    let (width, height) = file.level_dim(level);
    let out_len = file
        .transcoded_size(level, fmt)
        .map_err(|e| CodecError::Texture(format!("transcoded_size level {level}: {e}")))?;
    let mut data = vec![0_u8; out_len];
    file.transcode(level, 0, 0, fmt, &mut data)
        .map_err(|e| CodecError::Texture(format!("transcode level {level} to {target:?}: {e}")))?;
    Ok(TranscodedMipLevel {
        level,
        width,
        height,
        target,
        srgb,
        data,
    })
}

/// Transcoded GPU-ready mip level returned by [`transcode_ktx2_mip`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscodedMipLevel {
    /// Mip level index (`0` = highest resolution).
    pub level: u32,
    /// Mip width in pixels.
    pub width: u32,
    /// Mip height in pixels.
    pub height: u32,
    /// GPU block format.
    pub target: GpuTranscodeTarget,
    /// True if sRGB transfer function applies.
    pub srgb: bool,
    /// Tightly packed GPU block or pixel bytes ready for staging ring upload.
    pub data: Vec<u8>,
}
