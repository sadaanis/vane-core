//! Hierarchical Level of Detail (HLOD) spatial cell proxy builder.
//!
//! Combines all static prop instances inside a `big_space` cell into a single merged,
//! `meshopt-pure`-simplified HLOD proxy mesh with a Bevy `0.20` [`VisibilityRange`] for P2
//! adjacent-cell streaming.

use bevy::camera::visibility::VisibilityRange;
use glam::{Quat, Vec3};

use crate::lod_chain::{LodError, LodMeshData};

/// Static prop instance inside a cell merged into an HLOD proxy.
#[derive(Debug, Clone)]
pub struct HlodPropInstance<'a> {
    /// Source prop geometry.
    pub mesh: &'a LodMeshData,
    /// Local cell translation in meters.
    pub translation: Vec3,
    /// Orientation quaternion.
    pub rotation: Quat,
    /// Scale factor.
    pub scale: Vec3,
}

/// Merged, simplified HLOD proxy representing an entire spatial cell at distance.
#[derive(Clone)]
pub struct HlodCellProxy {
    /// Cell coordinate `[cx, cy, cz]` this HLOD represents.
    pub cell_coord: [i64; 3],
    /// Simplified merged proxy mesh.
    pub proxy_mesh: LodMeshData,
    /// Number of static prop instances collapsed into this single draw call.
    pub source_instance_count: usize,
    /// Total source triangle count prior to HLOD simplification.
    pub source_triangle_count: usize,
    /// Bevy `0.20` [`VisibilityRange`] at which this HLOD proxy replaces individual cell props.
    pub visibility_range: VisibilityRange,
}

impl std::fmt::Debug for HlodCellProxy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HlodCellProxy")
            .field("cell_coord", &self.cell_coord)
            .field("source_instance_count", &self.source_instance_count)
            .field("source_triangle_count", &self.source_triangle_count)
            .field("proxy_triangles", &self.proxy_mesh.triangle_count())
            .field("start_margin", &self.visibility_range.start_margin)
            .field("end_margin", &self.visibility_range.end_margin)
            .finish()
    }
}

/// Merges `instances` into cell-local space and simplifies them via `meshopt-pure 1.3.0` to
/// `target_triangles` (defaulting to a single P2 draw call per cell).
///
/// # Errors
/// Returns [`LodError::InvalidMesh`] if `instances` is empty or [`LodError::Meshopt`] on
/// simplification failure.
pub fn build_cell_hlod_proxy(
    cell_coord: [i64; 3],
    instances: &[HlodPropInstance<'_>],
    target_triangles: usize,
    activation_distance_m: f32,
    cull_distance_m: f32,
) -> Result<HlodCellProxy, LodError> {
    if instances.is_empty() {
        return Err(LodError::InvalidMesh(
            "cannot build HLOD proxy from zero prop instances".to_owned(),
        ));
    }

    let mut merged_positions = Vec::new();
    let mut merged_normals = Vec::new();
    let mut merged_indices = Vec::new();
    let mut source_triangle_count = 0_usize;

    for inst in instances {
        let base_vertex = u32::try_from(merged_positions.len()).map_err(|_| {
            LodError::InvalidMesh("merged HLOD vertex count exceeds u32".to_owned())
        })?;
        for (&pos, &nrm) in inst.mesh.positions.iter().zip(inst.mesh.normals.iter()) {
            let world_p = inst.rotation * (Vec3::from_array(pos) * inst.scale) + inst.translation;
            let world_n = (inst.rotation * Vec3::from_array(nrm)).normalize_or_zero();
            merged_positions.push(world_p.to_array());
            merged_normals.push(world_n.to_array());
        }
        for &idx in &inst.mesh.indices {
            merged_indices.push(base_vertex.saturating_add(idx));
        }
        source_triangle_count += inst.mesh.triangle_count();
    }

    let target_indices = (target_triangles.max(1) * 3).min(merged_indices.len());
    let flat_positions: Vec<f32> = merged_positions.iter().flat_map(|p| *p).collect();
    let mut simplified = vec![0_u32; merged_indices.len()];

    let mut out_len = meshoptimizer::simplify(
        &mut simplified,
        &merged_indices,
        merged_indices.len(),
        &flat_positions,
        merged_positions.len(),
        12,
        target_indices,
        0.15,
        0,
        None,
    )
    .map_err(|e| LodError::Meshopt(format!("HLOD simplify: {e:?}")))?;
    simplified.truncate(out_len);

    if simplified.len() > target_indices * 2 {
        let mut sloppy = vec![0_u32; merged_indices.len()];
        let sloppy_len = meshoptimizer::simplify_sloppy(
            &mut sloppy,
            &merged_indices,
            merged_indices.len(),
            &flat_positions,
            merged_positions.len(),
            12,
            None,
            target_indices,
            0.35,
            None,
        )
        .map_err(|e| LodError::Meshopt(format!("HLOD simplify_sloppy: {e:?}")))?;
        if sloppy_len >= 3 && sloppy_len < simplified.len() {
            sloppy.truncate(sloppy_len);
            simplified = sloppy;
            out_len = sloppy_len;
        }
    }

    if out_len < 3 {
        simplified = merged_indices;
    }

    // Optimize vertex cache for single-draw-call GPU submission.
    let mut cache_opt = vec![0_u32; simplified.len()];
    meshoptimizer::optimize_vertex_cache(
        &mut cache_opt,
        &simplified,
        simplified.len(),
        merged_positions.len(),
    )
    .map_err(|e| LodError::Meshopt(format!("HLOD vertex cache opt: {e:?}")))?;

    let margin = ((cull_distance_m - activation_distance_m) * 0.08).clamp(5.0, 100.0);
    let visibility_range = VisibilityRange {
        start_margin: (activation_distance_m - margin).max(0.0)..activation_distance_m,
        end_margin: (cull_distance_m - margin).max(activation_distance_m)..cull_distance_m,
        use_aabb: true,
    };

    Ok(HlodCellProxy {
        cell_coord,
        proxy_mesh: LodMeshData {
            positions: merged_positions,
            normals: merged_normals,
            indices: cache_opt,
        },
        source_instance_count: instances.len(),
        source_triangle_count,
        visibility_range,
    })
}
