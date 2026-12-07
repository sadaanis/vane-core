//! Canonical Asset Ingestion Pipeline for user imports & Generative MCP outputs:
//! - Meshes -> `uvunwrap 0.3.0` UV atlas check -> `vane-lod` (`meshopt-pure`) LOD0–LOD4 ->
//!   `oxijolt` static trimesh validation -> `blake3` CAS digest.
//! - Textures -> size/KTX2/RGBA8 validation -> `blake3` CAS digest.
//! - Audio -> `ebur128` integrated LUFS metering + gain calibration toward `-16.0 LUFS` -> `blake3` CAS digest.

use ebur128::{EbuR128, Mode};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use vane_audio::CANONICAL_SAMPLE_RATE_HZ;
use vane_lod::{LodChainConfig, LodMeshData, generate_lod_chain};
use vane_physics::{VanePhysicsConfig, VanePhysicsWorld};
use vane_protocol::AssetHash;
use vane_studio_app::VANE_TARGET_LUFS;

use crate::McpError;

/// Summary produced after pushing a mesh, texture, or audio asset through Vane's pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestedAssetReport {
    /// Semantic category (`"mesh"`, `"texture"`, `"audio"`).
    pub kind: String,
    /// Resulting `blake3` CAS digest ready for `https://vane.sadaani.com/cas/<hash>`.
    pub cas_hash: AssetHash,
    /// Encoded payload byte length.
    pub byte_len: u64,
    /// Number of generated LOD tiers (`5` for meshes, `1` otherwise).
    pub lod_count: usize,
    /// Number of UV-unwrapped output vertices (`uvunwrap 0.3.0`) for meshes.
    pub uv_vertex_count: usize,
    /// True if an `oxijolt` static collider compiled cleanly from the geometry.
    pub oxijolt_collider_ok: bool,
    /// Measured pre-normalization loudness (`LUFS`) for audio assets.
    pub measured_lufs: Option<f64>,
    /// Linear normalization multiplier applied toward `-16.0 LUFS`.
    pub calibrated_gain_linear: Option<f32>,
}

/// Runs Vane's full 3D mesh ingestion pipeline (`uvunwrap` -> `vane-lod` LOD0–4 -> `oxijolt`
/// static collider validation -> `blake3` CAS hash).
///
/// # Errors
/// Returns [`McpError::Ingest`] if geometry is empty, UV unwrapping fails, LOD generation fails,
/// or `oxijolt` fails to construct the collision shape.
pub fn ingest_mesh_asset(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
) -> Result<IngestedAssetReport, McpError> {
    if positions.is_empty() || indices.len() < 3 || !indices.len().is_multiple_of(3) {
        return Err(McpError::Ingest(
            "mesh must contain at least 1 valid triangle".to_owned(),
        ));
    }

    // 1. uvunwrap 0.3.0 automatic UV atlas check.
    let mesh_input = uvunwrap::MeshInput::new(positions, indices);
    let atlas = uvunwrap::generate(&[mesh_input], &uvunwrap::Options::default())
        .map_err(|err| McpError::Ingest(format!("uvunwrap failed: {err}")))?;
    let uv_vertex_count = atlas.meshes.first().map_or(0, |m| m.vertices.len());

    // 2. vane-lod (meshopt-pure) LOD0–LOD4 generation.
    let lod_input = LodMeshData {
        positions: positions.to_vec(),
        normals: if normals.len() == positions.len() {
            normals.to_vec()
        } else {
            vec![[0.0, 1.0, 0.0]; positions.len()]
        },
        indices: indices.to_vec(),
    };
    let lods = generate_lod_chain(&lod_input, &LodChainConfig::default())
        .map_err(|err| McpError::Ingest(format!("LOD chain failed: {err}")))?;

    // 3. Validate static trimesh collision in oxijolt.
    let mut phys = VanePhysicsWorld::new(VanePhysicsConfig::default())
        .map_err(|err| McpError::Ingest(format!("oxijolt init failed: {err}")))?;
    let glam_verts: Vec<Vec3> = positions.iter().map(|&p| Vec3::from_array(p)).collect();
    let tris: Vec<[u32; 3]> = indices.as_chunks::<3>().0.to_vec();
    phys.spawn_static_trimesh(1, DVec3::ZERO, &glam_verts, &tris, 0.8, 0.05)
        .map_err(|err| McpError::Ingest(format!("oxijolt trimesh collider failed: {err}")))?;

    let serialized = serde_json::to_vec(&lod_input)
        .map_err(|err| McpError::Ingest(format!("mesh encode failed: {err}")))?;

    Ok(IngestedAssetReport {
        kind: "mesh".to_owned(),
        cas_hash: AssetHash::hash_bytes(&serialized),
        byte_len: serialized.len() as u64,
        lod_count: lods.levels.len(),
        uv_vertex_count,
        oxijolt_collider_ok: true,
        measured_lufs: None,
        calibrated_gain_linear: None,
    })
}

/// Validates RGBA8 or `.ktx2` texture bytes and emits its `blake3` CAS digest.
///
/// # Errors
/// Returns [`McpError::Ingest`] if the pixel buffer is empty or does not match `width * height * 4`
/// (when not already a KTX2 container).
pub fn ingest_texture_asset(
    bytes: &[u8],
    width: u32,
    height: u32,
) -> Result<IngestedAssetReport, McpError> {
    if bytes.is_empty() {
        return Err(McpError::Ingest("empty texture payload".to_owned()));
    }
    let is_ktx2 = ktx2::Reader::new(bytes).is_ok();
    if !is_ktx2 {
        let expected_rgba = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        if expected_rgba == 0 || bytes.len() != expected_rgba {
            return Err(McpError::Ingest(format!(
                "expected valid KTX2 or {expected_rgba} RGBA8 bytes, got {} B",
                bytes.len()
            )));
        }
    }

    Ok(IngestedAssetReport {
        kind: "texture".to_owned(),
        cas_hash: AssetHash::hash_bytes(bytes),
        byte_len: bytes.len() as u64,
        lod_count: 1,
        uv_vertex_count: 0,
        oxijolt_collider_ok: false,
        measured_lufs: None,
        calibrated_gain_linear: None,
    })
}

/// Measures mono/stereo `f32` PCM loudness via `ebur128` (`Mode::I`) and computes calibrated gain
/// toward `-16.0 LUFS` alongside the normalized `blake3` CAS digest.
///
/// # Errors
/// Returns [`McpError::Ingest`] if `pcm_interleaved` is empty or `ebur128` rejects parameters.
pub fn ingest_audio_asset(
    channels: u32,
    sample_rate_hz: u32,
    pcm_interleaved: &[f32],
) -> Result<(IngestedAssetReport, Vec<f32>), McpError> {
    let ch = channels.max(1);
    let sr = if sample_rate_hz == 0 {
        CANONICAL_SAMPLE_RATE_HZ
    } else {
        sample_rate_hz
    };
    if pcm_interleaved.len() < ch as usize {
        return Err(McpError::Ingest("audio buffer is too short".to_owned()));
    }

    let mut meter = EbuR128::new(ch, sr, Mode::I | Mode::SAMPLE_PEAK)
        .map_err(|err| McpError::Ingest(format!("ebur128 init failed: {err:?}")))?;
    meter
        .add_frames_f32(pcm_interleaved)
        .map_err(|err| McpError::Ingest(format!("ebur128 add_frames failed: {err:?}")))?;

    let measured = meter
        .loudness_global()
        .unwrap_or(f64::from(VANE_TARGET_LUFS));
    let gain_linear = if measured.is_finite() && measured > -70.0 {
        let delta_db = (f64::from(VANE_TARGET_LUFS) - measured).clamp(-24.0, 24.0);
        #[allow(clippy::cast_possible_truncation)]
        let g = 10.0_f64.powf(delta_db / 20.0) as f32;
        g
    } else {
        1.0
    };

    let normalized: Vec<f32> = pcm_interleaved
        .iter()
        .map(|&s| (s * gain_linear).clamp(-0.98, 0.98))
        .collect();
    let mut byte_buf = Vec::with_capacity(normalized.len() * 4);
    for sample in &normalized {
        byte_buf.extend_from_slice(&sample.to_le_bytes());
    }

    let report = IngestedAssetReport {
        kind: "audio".to_owned(),
        cas_hash: AssetHash::hash_bytes(&byte_buf),
        byte_len: byte_buf.len() as u64,
        lod_count: 1,
        uv_vertex_count: 0,
        oxijolt_collider_ok: false,
        measured_lufs: Some(measured),
        calibrated_gain_linear: Some(gain_linear),
    };
    Ok((report, normalized))
}
