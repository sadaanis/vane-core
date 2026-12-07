//! Tier 2 `TEXCOORD_1` non-overlapping lightmap UV atlas packing using pure-Rust `uvunwrap 0.3.0`.

use serde::{Deserialize, Serialize};
use uvunwrap::{Density, MeshInput, Options, generate};

use crate::GiBakerError;

/// Re-indexed mesh output carrying baked world positions, normals, and packed `TEXCOORD_1` UVs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightmapAtlasMesh {
    /// Atlas page width in pixels.
    pub atlas_width: u32,
    /// Atlas page height in pixels.
    pub atlas_height: u32,
    /// Vertex world positions duplicated cleanly across UV chart seams.
    pub positions: Vec<[f32; 3]>,
    /// Unit surface normals corresponding 1:1 with `positions`.
    pub normals: Vec<[f32; 3]>,
    /// Linear base-color albedo `[0, 1]` corresponding 1:1 with `positions`.
    pub albedos: Vec<[f32; 3]>,
    /// Non-overlapping normalized `[0.0, 1.0]^2` `TEXCOORD_1` coordinates.
    pub texcoord_1: Vec<[f32; 2]>,
    /// Triangle index buffer (`len % 3 == 0`).
    pub indices: Vec<u32>,
}

/// Automatically segments, parameterizes, and packs `TEXCOORD_1` lightmap UVs via `uvunwrap 0.3.0`.
///
/// # Errors
/// Returns [`GiBakerError::InvalidInput`] if geometry is empty or `uvunwrap` fails parameterization.
pub fn pack_lightmap_uv_atlas(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    albedos: &[[f32; 3]],
    indices: &[u32],
    resolution: u32,
    padding_px: u32,
) -> Result<LightmapAtlasMesh, GiBakerError> {
    if positions.is_empty() || indices.len() < 3 || !indices.len().is_multiple_of(3) {
        return Err(GiBakerError::InvalidInput(
            "lightmap UV mesh must have at least 1 triangle".to_owned(),
        ));
    }

    let opts = Options {
        density: Density::Auto {
            page_size: resolution.max(16),
        },
        padding: padding_px.max(1),
        ..Options::default()
    };

    let input = MeshInput::new(positions, indices);
    let atlas = generate(&[input], &opts)
        .map_err(|err| GiBakerError::InvalidInput(format!("uvunwrap failed: {err}")))?;
    let out = atlas.meshes.first().ok_or_else(|| {
        GiBakerError::InvalidInput("uvunwrap returned empty mesh list".to_owned())
    })?;

    let mut out_pos = Vec::with_capacity(out.vertices.len());
    let mut out_nrm = Vec::with_capacity(out.vertices.len());
    let mut out_alb = Vec::with_capacity(out.vertices.len());
    let mut out_uv = Vec::with_capacity(out.vertices.len());

    for v in &out.vertices {
        let src = v.xref as usize;
        out_pos.push(positions[src]);
        out_nrm.push(normals.get(src).copied().unwrap_or([0.0, 1.0, 0.0]));
        out_alb.push(albedos.get(src).copied().unwrap_or([0.8, 0.8, 0.8]));
        out_uv.push([v.uv[0].clamp(0.0, 1.0), v.uv[1].clamp(0.0, 1.0)]);
    }

    Ok(LightmapAtlasMesh {
        atlas_width: atlas.width.max(16),
        atlas_height: atlas.height.max(16),
        positions: out_pos,
        normals: out_nrm,
        albedos: out_alb,
        texcoord_1: out_uv,
        indices: out.indices.clone(),
    })
}
