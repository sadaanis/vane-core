//! Tier 2 Virtualized Meshlet DAG builder (`meshopt-pure 1.3.0`) with `64`-vertex /
//! `124`-triangle clusters, spatial `partition_clusters` grouping, and monotonic group
//! simplification error bounds.

use std::collections::BTreeMap;

use glam::Vec3;
use meshoptimizer::{
    Meshlet, SIMPLIFY_LOCK_BORDER, build_meshlets, build_meshlets_bound, compute_meshlet_bounds,
    partition_clusters, simplify,
};
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

use crate::{LodError, LodMeshData};

/// Maximum unique vertices per meshlet cluster (`<= 64`).
pub const MESHLET_MAX_VERTICES: usize = 64;
/// Maximum triangles per meshlet cluster (`<= 124`).
pub const MESHLET_MAX_TRIANGLES: usize = 124;
/// Target child cluster count grouped per DAG merge node.
pub const MESHLET_GROUP_TARGET_CLUSTERS: usize = 4;

/// Single packed meshlet cluster (`<= 64` vertices, `<= 124` triangles) in a [`MeshletDag`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshletNode {
    /// Global index in [`MeshletDag::meshlets`].
    pub id: u32,
    /// Hierarchy level (`0` = finest base clusters, higher = coarser parent clusters).
    pub level: u32,
    /// Owning group index in [`MeshletDag::groups`].
    pub group_id: u32,
    /// Unique vertex count (`<= 64`).
    pub vertex_count: u32,
    /// Triangle count (`<= 124`).
    pub triangle_count: u32,
    /// Offset into [`MeshletDag::meshlet_vertices`].
    pub vertex_offset: u32,
    /// Byte offset into [`MeshletDag::meshlet_triangles`].
    pub triangle_offset: u32,
    /// Bounding sphere center in object space.
    pub center: [f32; 3],
    /// Bounding sphere radius in object space.
    pub radius: f32,
    /// Normal cone apex in object space.
    pub cone_apex: [f32; 3],
    /// Unit normal cone axis.
    pub cone_axis: [f32; 3],
    /// Normal cone cutoff `cos(angle / 2)` (values `>= 1.0` disable cone culling).
    pub cone_cutoff: f32,
    /// Inherited group geometric error threshold (`<= parent_error`).
    pub error: f32,
    /// Optional coarser parent group ID whose error bounds this node's simplification ceiling.
    pub parent_group_id: Option<u32>,
}

/// Spatial group of sibling meshlets simplified atomically to prevent crack seams along boundaries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshletGroup {
    /// Global index in [`MeshletDag::groups`].
    pub id: u32,
    /// DAG depth (`0` = leaf groups).
    pub level: u32,
    /// Bounding sphere center enclosing all child meshlets.
    pub center: [f32; 3],
    /// Enclosing bounding sphere radius.
    pub radius: f32,
    /// Monotonic group error (`error >= max(child.error)` for every child group).
    pub error: f32,
    /// Parent group error (`f32::INFINITY` for root groups).
    pub parent_error: f32,
    /// Meshlet IDs belonging to this group.
    pub meshlet_ids: Vec<u32>,
    /// Child group IDs simplified into this group (`empty` at level `0`).
    pub child_group_ids: Vec<u32>,
}

/// Complete hierarchical Tier 2 Meshlet DAG ready for GPU task culling or cut selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshletDag {
    /// BLAKE3 digest of all source vertices & indices.
    pub source_hash: AssetHash,
    /// Source vertex positions `[x, y, z]`.
    pub positions: Vec<[f32; 3]>,
    /// Shared vertex indices referenced by `meshlets`.
    pub meshlet_vertices: Vec<u32>,
    /// Packed `u8` local micro-indices (`3` bytes per triangle).
    pub meshlet_triangles: Vec<u8>,
    /// All meshlets across levels `0..max_level`.
    pub meshlets: Vec<MeshletNode>,
    /// Spatial simplification groups linking level `L` to level `L + 1`.
    pub groups: Vec<MeshletGroup>,
    /// Maximum hierarchy level present in this DAG.
    pub max_level: u32,
}

impl MeshletDag {
    /// Selects a crack-free LOD cut across the DAG for a view at `view_pos` such that selected
    /// meshlets satisfy `node.error <= pixel_world_threshold <= parent_error`.
    #[must_use]
    pub fn select_cut(
        &self,
        view_pos: Vec3,
        fov_y_rad: f32,
        screen_height_px: f32,
        max_pixel_error: f32,
    ) -> Vec<u32> {
        let proj_scale = (screen_height_px.max(64.0) * 0.5) / (fov_y_rad * 0.5).tan().max(0.05);
        let mut selected = Vec::new();
        for group in &self.groups {
            let center = Vec3::from_array(group.center);
            let dist = (center.distance(view_pos) - group.radius).max(0.1);
            let err_px = (group.error / dist) * proj_scale;
            let parent_err_px = if group.parent_error.is_finite() {
                (group.parent_error / dist) * proj_scale
            } else {
                f32::INFINITY
            };
            if err_px <= max_pixel_error && parent_err_px > max_pixel_error {
                selected.extend_from_slice(&group.meshlet_ids);
            }
        }
        selected
    }
}

/// Builds a hierarchical `64`-vertex / `124`-triangle meshlet DAG with strictly monotonic parent
/// error bounds using `meshopt-pure 1.3.0`.
///
/// # Errors
/// Returns [`LodError::InvalidMesh`] for empty/non-triangle meshes or [`LodError::Meshopt`] if
/// `meshopt_pure` reports invalid geometry.
pub fn build_meshlet_dag(mesh: &LodMeshData) -> Result<MeshletDag, LodError> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 || !mesh.indices.len().is_multiple_of(3)
    {
        return Err(LodError::InvalidMesh(
            "meshlet DAG requires non-empty triangle geometry".to_owned(),
        ));
    }

    let flat_positions: Vec<f32> = mesh.positions.iter().flatten().copied().collect();
    let vtx_count = mesh.positions.len();
    let mut hasher_buf = Vec::with_capacity(flat_positions.len() * 4 + mesh.indices.len() * 4);
    for f in &flat_positions {
        hasher_buf.extend_from_slice(&f.to_le_bytes());
    }
    for idx in &mesh.indices {
        hasher_buf.extend_from_slice(&idx.to_le_bytes());
    }
    let source_hash = AssetHash::hash_bytes(&hasher_buf);

    let mut dag = MeshletDag {
        source_hash,
        positions: mesh.positions.clone(),
        meshlet_vertices: Vec::new(),
        meshlet_triangles: Vec::new(),
        meshlets: Vec::new(),
        groups: Vec::new(),
        max_level: 0,
    };

    // Level 0: pack base geometry into 64v/124t meshlets.
    let level0_ids =
        append_meshlets_for_indices(&mut dag, &flat_positions, vtx_count, &mesh.indices, 0, 0.0)?;

    // Partition level 0 meshlets into spatial groups and build coarser DAG levels recursively.
    let mut current_group_ids = create_groups_for_level(
        &mut dag,
        0,
        &level0_ids,
        &flat_positions,
        vtx_count,
        Vec::new(),
    )?;

    let mut level = 1_u32;
    while current_group_ids.len() > 1 && level < 8 {
        let next_group_ids = build_parent_dag_level(
            &mut dag,
            &flat_positions,
            vtx_count,
            &current_group_ids,
            level,
        )?;
        if next_group_ids.is_empty() {
            break;
        }
        dag.max_level = level;
        current_group_ids = next_group_ids;
        level += 1;
    }

    Ok(dag)
}

fn build_parent_dag_level(
    dag: &mut MeshletDag,
    flat_positions: &[f32],
    vtx_count: usize,
    current_group_ids: &[u32],
    level: u32,
) -> Result<Vec<u32>, LodError> {
    let mut next_group_ids = Vec::new();
    for chunk in current_group_ids.chunks(2) {
        let mut merged_indices = Vec::new();
        let mut max_child_err = 0.0_f32;
        for &gid in chunk {
            let g = &dag.groups[gid as usize];
            max_child_err = max_child_err.max(g.error);
            for &mid in &g.meshlet_ids {
                gather_meshlet_global_indices(dag, mid, &mut merged_indices);
            }
        }
        if merged_indices.len() < 6 {
            continue;
        }
        let target_idx = ((merged_indices.len() / 6).max(2)) * 3;
        let mut simplified = vec![0_u32; merged_indices.len()];
        let mut step_err = 0.0_f32;
        let out_len = simplify(
            &mut simplified,
            &merged_indices,
            merged_indices.len(),
            flat_positions,
            vtx_count,
            12,
            target_idx,
            0.25,
            SIMPLIFY_LOCK_BORDER,
            Some(&mut step_err),
        )
        .map_err(|e| LodError::Meshopt(format!("DAG group simplify failed: {e:?}")))?;
        simplified.truncate(out_len);
        if simplified.len() < 3 {
            continue;
        }

        let parent_err = max_child_err + step_err.max(1e-4);
        let new_mids = append_meshlets_for_indices(
            dag,
            flat_positions,
            vtx_count,
            &simplified,
            level,
            parent_err,
        )?;
        let parent_groups = create_groups_for_level(
            dag,
            level,
            &new_mids,
            flat_positions,
            vtx_count,
            chunk.to_vec(),
        )?;
        for &pgid in &parent_groups {
            let pg_err = dag.groups[pgid as usize].error;
            for &cgid in chunk {
                dag.groups[cgid as usize].parent_error = pg_err;
                for mid in dag.groups[cgid as usize].meshlet_ids.clone() {
                    dag.meshlets[mid as usize].parent_group_id = Some(pgid);
                }
            }
        }
        next_group_ids.extend(parent_groups);
    }
    Ok(next_group_ids)
}

fn append_meshlets_for_indices(
    dag: &mut MeshletDag,
    flat_positions: &[f32],
    vtx_count: usize,
    indices: &[u32],
    level: u32,
    error: f32,
) -> Result<Vec<u32>, LodError> {
    let bound = build_meshlets_bound(indices.len(), MESHLET_MAX_VERTICES, MESHLET_MAX_TRIANGLES)
        .map_err(|e| LodError::Meshopt(format!("build_meshlets_bound failed: {e:?}")))?;
    let mut raw_meshlets = vec![Meshlet::default(); bound];
    let mut m_verts = vec![0_u32; indices.len()];
    let mut m_tris = vec![0_u8; indices.len() + bound * 4];

    let count = build_meshlets(
        &mut raw_meshlets,
        &mut m_verts,
        &mut m_tris,
        indices,
        indices.len(),
        flat_positions,
        vtx_count,
        12,
        MESHLET_MAX_VERTICES,
        MESHLET_MAX_TRIANGLES,
        0.5,
    )
    .map_err(|e| LodError::Meshopt(format!("build_meshlets failed: {e:?}")))?;

    let v_base = u32::try_from(dag.meshlet_vertices.len())
        .map_err(|_| LodError::InvalidMesh("meshlet vertex buffer overflow".to_owned()))?;
    let t_base = u32::try_from(dag.meshlet_triangles.len())
        .map_err(|_| LodError::InvalidMesh("meshlet triangle buffer overflow".to_owned()))?;

    let mut created_ids = Vec::with_capacity(count);
    let mut used_v = 0_usize;
    let mut used_t = 0_usize;
    for m in &raw_meshlets[..count] {
        let vo = m.vertex_offset as usize;
        let to = m.triangle_offset as usize;
        let vc = m.vertex_count as usize;
        let tc = m.triangle_count as usize;
        used_v = used_v.max(vo + vc);
        used_t = used_t.max(to + tc * 3);

        let bounds = compute_meshlet_bounds(
            &m_verts[vo..vo + vc],
            &m_tris[to..to + tc * 3],
            tc,
            flat_positions,
            vtx_count,
            12,
        )
        .map_err(|e| LodError::Meshopt(format!("compute_meshlet_bounds failed: {e:?}")))?;

        let id = u32::try_from(dag.meshlets.len())
            .map_err(|_| LodError::InvalidMesh("meshlet count overflow".to_owned()))?;
        dag.meshlets.push(MeshletNode {
            id,
            level,
            group_id: 0,
            vertex_count: m.vertex_count,
            triangle_count: m.triangle_count,
            vertex_offset: v_base + m.vertex_offset,
            triangle_offset: t_base + m.triangle_offset,
            center: bounds.center,
            radius: bounds.radius,
            cone_apex: bounds.cone_apex,
            cone_axis: bounds.cone_axis,
            cone_cutoff: bounds.cone_cutoff,
            error,
            parent_group_id: None,
        });
        created_ids.push(id);
    }

    dag.meshlet_vertices.extend_from_slice(&m_verts[..used_v]);
    dag.meshlet_triangles.extend_from_slice(&m_tris[..used_t]);
    Ok(created_ids)
}

fn create_groups_for_level(
    dag: &mut MeshletDag,
    level: u32,
    meshlet_ids: &[u32],
    flat_positions: &[f32],
    vtx_count: usize,
    child_group_ids: Vec<u32>,
) -> Result<Vec<u32>, LodError> {
    if meshlet_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut cluster_indices = Vec::new();
    let mut cluster_counts = Vec::with_capacity(meshlet_ids.len());
    for &mid in meshlet_ids {
        let before = cluster_indices.len();
        gather_meshlet_global_indices(dag, mid, &mut cluster_indices);
        cluster_counts.push(u32::try_from(cluster_indices.len() - before).unwrap_or(0));
    }

    let mut part_ids = vec![0_u32; meshlet_ids.len()];
    let _num_parts = partition_clusters(
        &mut part_ids,
        &cluster_indices,
        cluster_indices.len(),
        &cluster_counts,
        meshlet_ids.len(),
        Some(flat_positions),
        vtx_count,
        12,
        MESHLET_GROUP_TARGET_CLUSTERS,
    )
    .map_err(|e| LodError::Meshopt(format!("partition_clusters failed: {e:?}")))?;

    let mut grouped: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&mid, &pid) in meshlet_ids.iter().zip(&part_ids) {
        grouped.entry(pid).or_default().push(mid);
    }

    let mut new_group_ids = Vec::with_capacity(grouped.len());
    for (_pid, mids) in grouped {
        let gid = u32::try_from(dag.groups.len())
            .map_err(|_| LodError::InvalidMesh("meshlet group count overflow".to_owned()))?;
        let mut center = Vec3::ZERO;
        let mut max_err = 0.0_f32;
        for &mid in &mids {
            let node = &mut dag.meshlets[mid as usize];
            node.group_id = gid;
            center += Vec3::from_array(node.center);
            max_err = max_err.max(node.error);
        }
        #[allow(clippy::cast_precision_loss)]
        {
            center /= mids.len() as f32;
        }
        let mut radius = 0.0_f32;
        for &mid in &mids {
            let node = &dag.meshlets[mid as usize];
            let d = Vec3::from_array(node.center).distance(center) + node.radius;
            radius = radius.max(d);
        }
        for &cid in &child_group_ids {
            max_err = max_err.max(dag.groups[cid as usize].error);
        }
        dag.groups.push(MeshletGroup {
            id: gid,
            level,
            center: center.to_array(),
            radius,
            error: max_err,
            parent_error: f32::INFINITY,
            meshlet_ids: mids,
            child_group_ids: child_group_ids.clone(),
        });
        new_group_ids.push(gid);
    }
    Ok(new_group_ids)
}

fn gather_meshlet_global_indices(dag: &MeshletDag, meshlet_id: u32, out: &mut Vec<u32>) {
    let m = &dag.meshlets[meshlet_id as usize];
    let vo = m.vertex_offset as usize;
    let to = m.triangle_offset as usize;
    let tc = m.triangle_count as usize;
    for &local_idx in &dag.meshlet_triangles[to..to + tc * 3] {
        out.push(dag.meshlet_vertices[vo + usize::from(local_idx)]);
    }
}
