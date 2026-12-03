//! Tier 1 automated `meshopt-pure 1.3.0` LOD0–LOD4 mesh chain generator bound to Bevy `0.20`
//! [`VisibilityRange`].

use bevy::camera::visibility::VisibilityRange;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default triangle-retention ratios for LOD0 through LOD4.
pub const DEFAULT_LOD_RATIOS: [f32; 5] = [1.0, 0.50, 0.25, 0.12, 0.05];
/// Default world-space switching distances (in meters) for LOD0 through LOD4.
pub const DEFAULT_LOD_DISTANCES_M: [f32; 6] = [0.0, 35.0, 90.0, 220.0, 550.0, 2000.0];

/// Errors produced during Tier 1 LOD generation.
#[derive(Debug, Error)]
pub enum LodError {
    /// Source mesh has empty geometry or invalid index count.
    #[error("invalid source mesh: {0}")]
    InvalidMesh(String),
    /// `meshopt-pure` simplification or optimization error.
    #[error("meshopt-pure error: {0}")]
    Meshopt(String),
}

/// Platform-agnostic triangle mesh geometry processed by `vane-lod`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LodMeshData {
    /// Vertex positions in local object space (`x, y, z`).
    pub positions: Vec<[f32; 3]>,
    /// Per-vertex unit normals (`x, y, z`), matching `positions.len()`.
    pub normals: Vec<[f32; 3]>,
    /// Triangle index list (`len % 3 == 0`).
    pub indices: Vec<u32>,
}

impl LodMeshData {
    /// Number of triangles in this mesh.
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Computes axis-aligned bounding box `(min, max)` of vertex positions.
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for &p in &self.positions {
            let v = Vec3::from_array(p);
            min = min.min(v);
            max = max.max(v);
        }
        if !min.is_finite() {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        (min, max)
    }
}

/// Configuration for generating a 5-level LOD0–LOD4 chain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodChainConfig {
    /// Target triangle-count ratios for LOD0..=LOD4 (`(0.0, 1.0]`).
    pub target_ratios: [f32; 5],
    /// Maximum allowed geometric simplification error for LOD0..=LOD4.
    pub max_errors: [f32; 5],
    /// Distance boundaries in meters `[lod0_start, lod1_start, lod2_start, lod3_start, lod4_start, cull_end]`.
    pub distance_bands_m: [f32; 6],
    /// Cross-fade dither margin fraction applied between adjacent [`VisibilityRange`] bands.
    pub crossfade_margin_fraction: f32,
    /// Allow `simplify_sloppy` fallback for aggressive LOD3/LOD4 silhouettes when strict QEM
    /// cannot reach the target triangle budget.
    pub allow_sloppy_far_lods: bool,
}

impl Default for LodChainConfig {
    fn default() -> Self {
        Self {
            target_ratios: DEFAULT_LOD_RATIOS,
            max_errors: [0.0, 0.015, 0.04, 0.09, 0.20],
            distance_bands_m: DEFAULT_LOD_DISTANCES_M,
            crossfade_margin_fraction: 0.10,
            allow_sloppy_far_lods: true,
        }
    }
}

/// One generated LOD level (`0..=4`) paired with its Bevy `0.20` [`VisibilityRange`].
#[derive(Clone)]
pub struct GeneratedLodLevel {
    /// LOD tier index (`0` = full detail, `4` = lowest mesh detail before impostor/HLOD).
    pub lod_index: u8,
    /// Optimized triangle mesh for this LOD tier.
    pub mesh: LodMeshData,
    /// Achieved geometric error reported by `meshopt-pure`.
    pub achieved_error: f32,
    /// Bevy `0.20` [`VisibilityRange`] component ready to insert on this LOD entity.
    pub visibility_range: VisibilityRange,
}

impl std::fmt::Debug for GeneratedLodLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneratedLodLevel")
            .field("lod_index", &self.lod_index)
            .field("triangles", &self.mesh.triangle_count())
            .field("achieved_error", &self.achieved_error)
            .field("start_margin", &self.visibility_range.start_margin)
            .field("end_margin", &self.visibility_range.end_margin)
            .finish()
    }
}

/// Complete LOD0–LOD4 chain produced by [`generate_lod_chain`].
#[derive(Debug, Clone)]
pub struct GeneratedLodChain {
    /// Five ordered LOD tiers (`LOD0..=LOD4`).
    pub levels: Vec<GeneratedLodLevel>,
}

/// Computes a smooth cross-fading Bevy `0.20` [`VisibilityRange`] for `lod_index` (`0..=4`).
pub fn visibility_range_for_lod(lod_index: usize, config: &LodChainConfig) -> VisibilityRange {
    let idx = lod_index.min(4);
    let band_start = config.distance_bands_m[idx];
    let band_end = config.distance_bands_m[idx + 1].max(band_start + 1.0);
    let band_span = band_end - band_start;
    let margin = (band_span * config.crossfade_margin_fraction).clamp(0.0, band_span * 0.25);

    let start_start = if idx == 0 {
        0.0
    } else {
        (band_start - margin).max(0.0)
    };
    let start_end = band_start;
    let end_start = (band_end - margin).max(start_end);
    let end_end = band_end;

    VisibilityRange {
        start_margin: start_start..start_end,
        end_margin: end_start..end_end,
        use_aabb: true,
    }
}

/// Generates a deterministic 5-level **LOD0–LOD4** chain using `meshopt-pure 1.3.0` (vertex-cache
/// optimization + QEM simplification + sloppy far-LOD fallback + vertex-fetch compaction) and
/// binds each level to a Bevy `0.20` [`VisibilityRange`].
///
/// # Errors
/// Returns [`LodError::InvalidMesh`] or [`LodError::Meshopt`] if the source geometry is malformed.
pub fn generate_lod_chain(
    source: &LodMeshData,
    config: &LodChainConfig,
) -> Result<GeneratedLodChain, LodError> {
    if source.positions.is_empty()
        || source.indices.is_empty()
        || !source.indices.len().is_multiple_of(3)
    {
        return Err(LodError::InvalidMesh(
            "mesh must contain non-empty vertices and triangle indices (len % 3 == 0)".to_owned(),
        ));
    }
    if source.normals.len() != source.positions.len() {
        return Err(LodError::InvalidMesh(format!(
            "normals len {} must match positions len {}",
            source.normals.len(),
            source.positions.len()
        )));
    }

    let flat_positions: Vec<f32> = source.positions.iter().flat_map(|p| *p).collect();
    let vertex_count = source.positions.len();
    let base_index_count = source.indices.len();

    let mut levels = Vec::with_capacity(5);

    for lod_idx in 0..5 {
        let ratio = config.target_ratios[lod_idx].clamp(0.02, 1.0);
        let max_err = config.max_errors[lod_idx];
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let target_indices =
            (((base_index_count as f32) * ratio) as usize / 3 * 3).clamp(3, base_index_count);

        let (mut simplified_indices, achieved_error) = if lod_idx == 0 {
            (source.indices.clone(), 0.0_f32)
        } else {
            let mut dst = vec![0_u32; base_index_count];
            let mut result_err = 0.0_f32;
            let count = meshoptimizer::simplify(
                &mut dst,
                &source.indices,
                base_index_count,
                &flat_positions,
                vertex_count,
                12,
                target_indices,
                max_err,
                0,
                Some(&mut result_err),
            )
            .map_err(|e| LodError::Meshopt(format!("simplify LOD{lod_idx}: {e:?}")))?;
            dst.truncate(count);

            // For aggressive far LOD3/LOD4 silhouettes, fall back to `simplify_sloppy` if QEM
            // could not hit near the target triangle count due to seam constraints.
            if config.allow_sloppy_far_lods && lod_idx >= 3 && dst.len() > target_indices * 2 {
                let mut sloppy_dst = vec![0_u32; base_index_count];
                let mut sloppy_err = 0.0_f32;
                let sloppy_count = meshoptimizer::simplify_sloppy(
                    &mut sloppy_dst,
                    &source.indices,
                    base_index_count,
                    &flat_positions,
                    vertex_count,
                    12,
                    None,
                    target_indices,
                    max_err.max(0.25),
                    Some(&mut sloppy_err),
                )
                .map_err(|e| LodError::Meshopt(format!("simplify_sloppy LOD{lod_idx}: {e:?}")))?;
                if sloppy_count >= 3 && sloppy_count < dst.len() {
                    sloppy_dst.truncate(sloppy_count);
                    dst = sloppy_dst;
                    result_err = sloppy_err;
                }
            }

            if dst.len() < 3 {
                (source.indices.clone(), 0.0)
            } else {
                (dst, result_err)
            }
        };

        // Optimize GPU post-transform vertex cache locality for every LOD level.
        let mut cache_opt = vec![0_u32; simplified_indices.len()];
        meshoptimizer::optimize_vertex_cache(
            &mut cache_opt,
            &simplified_indices,
            simplified_indices.len(),
            vertex_count,
        )
        .map_err(|e| LodError::Meshopt(format!("optimize_vertex_cache LOD{lod_idx}: {e:?}")))?;
        simplified_indices = cache_opt;

        // Compact unused vertices for memory-efficient LOD streaming.
        let compacted = compact_mesh_vertices(source, &simplified_indices);

        levels.push(GeneratedLodLevel {
            lod_index: u8::try_from(lod_idx).unwrap_or(4),
            mesh: compacted,
            achieved_error,
            visibility_range: visibility_range_for_lod(lod_idx, config),
        });
    }

    Ok(GeneratedLodChain { levels })
}

fn compact_mesh_vertices(source: &LodMeshData, indices: &[u32]) -> LodMeshData {
    let mut remap = vec![u32::MAX; source.positions.len()];
    let mut new_positions = Vec::new();
    let mut new_normals = Vec::new();
    let mut new_indices = Vec::with_capacity(indices.len());

    for &old_idx in indices {
        let old = old_idx as usize;
        if old >= source.positions.len() {
            continue;
        }
        let mapped = if remap[old] == u32::MAX {
            let next = u32::try_from(new_positions.len()).unwrap_or(u32::MAX);
            remap[old] = next;
            new_positions.push(source.positions[old]);
            new_normals.push(source.normals[old]);
            next
        } else {
            remap[old]
        };
        new_indices.push(mapped);
    }

    LodMeshData {
        positions: new_positions,
        normals: new_normals,
        indices: new_indices,
    }
}
