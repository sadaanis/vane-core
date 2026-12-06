//! Asynchronous `block-mesh-bgm 0.2.5` binary greedy voxel chunk meshing, incremental `oxijolt`
//! triangle-mesh collider swapping, and navmesh dirty-tile notification (`vane:game/voxel`).

use std::collections::{BTreeMap, BTreeSet};

use bevy::prelude::*;
use block_mesh::ndshape::{ConstShape, ConstShape3u32};
use block_mesh::{MergeVoxel, RIGHT_HANDED_Y_UP_CONFIG, Voxel, VoxelVisibility};
use block_mesh_bgm::{BinaryGreedyQuadsBuffer, binary_greedy_quads};
use glam::{DVec3, Vec3};
use vane_physics::VanePhysicsWorld;

/// Interior edge length of each cubic voxel chunk in meters/voxels (`16 x 16 x 16`).
pub const VOXEL_CHUNK_EDGE: i32 = 16;

/// Padded chunk shape including 1-voxel neighbor border on all 6 sides (`18 x 18 x 18`).
pub type PaddedChunkShape = ConstShape3u32<18, 18, 18>;

/// Base logical entity offset reserved for dynamically rebuilt voxel chunk colliders in `oxijolt`.
const VOXEL_COLLIDER_ID_BASE: u64 = 0x7000_0000_0000_0000;

/// Single voxel cell inside a destructible chunk volume (`0` = Air/Empty, `1..` = Solid material).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VaneVoxel(pub u16);

impl Voxel for VaneVoxel {
    fn get_visibility(&self) -> VoxelVisibility {
        if self.0 == 0 {
            VoxelVisibility::Empty
        } else {
            VoxelVisibility::Opaque
        }
    }
}

impl MergeVoxel for VaneVoxel {
    type MergeValue = u16;

    fn merge_value(&self) -> u16 {
        self.0
    }
}

/// Extracted greedy triangle mesh produced by `block-mesh-bgm` for a `16^3` chunk.
#[derive(Debug, Clone, Default)]
pub struct ChunkMeshData {
    /// Local-space vertices relative to the chunk origin `[0, 16] m`.
    pub positions: Vec<Vec3>,
    /// Per-vertex outward face normals.
    pub normals: Vec<Vec3>,
    /// Counterclockwise triangle index triples.
    pub indices: Vec<[u32; 3]>,
}

/// Sparse `16 x 16 x 16` voxel chunk storing dense material IDs.
#[derive(Debug, Clone)]
pub struct VoxelChunk {
    cells: Vec<u16>,
}

impl Default for VoxelChunk {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl VoxelChunk {
    const LEN: usize =
        (VOXEL_CHUNK_EDGE as usize) * (VOXEL_CHUNK_EDGE as usize) * (VOXEL_CHUNK_EDGE as usize);

    /// Creates an air-filled chunk (`material_id == 0`).
    pub fn new_empty() -> Self {
        Self {
            cells: vec![0; Self::LEN],
        }
    }

    /// Creates a uniformly filled solid chunk with `material_id`.
    pub fn new_filled(material_id: u16) -> Self {
        Self {
            cells: vec![material_id; Self::LEN],
        }
    }

    fn index(lx: usize, ly: usize, lz: usize) -> usize {
        lx + ly * 16 + lz * 256
    }

    /// Gets the material ID at local coordinates `0..16`.
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        self.cells[Self::index(lx, ly, lz)]
    }

    /// Sets the material ID at local coordinates `0..16`.
    pub fn set(&mut self, lx: usize, ly: usize, lz: usize, material_id: u16) {
        self.cells[Self::index(lx, ly, lz)] = material_id;
    }

    /// Returns `true` if every voxel in this chunk is empty (`0`).
    pub fn is_all_empty(&self) -> bool {
        self.cells.iter().all(|&m| m == 0)
    }
}

/// Multi-volume destructible voxel manager bridging `vane:game/voxel` into `block-mesh-bgm` +
/// incremental `oxijolt` colliders.
#[derive(Resource, Debug, Default, Clone)]
pub struct VoxelWorld {
    /// Stored chunks keyed by `(volume_id, chunk_coord: [i32; 3])`.
    pub chunks: BTreeMap<(u32, [i32; 3]), VoxelChunk>,
    /// Chunks requiring greedy remesh + collider swap.
    pub dirty_chunks: BTreeSet<(u32, [i32; 3])>,
    /// Latest extracted render/collider meshes per chunk.
    pub meshes: BTreeMap<(u32, [i32; 3]), ChunkMeshData>,
    /// Mapping from chunk key to active `oxijolt` logical entity ID.
    pub active_colliders: BTreeMap<(u32, [i32; 3]), u64>,
    /// Chunks dirtied for downstream navmesh tile invalidation (Phase 13 `vane-terrain`).
    pub dirty_navmesh_tiles: BTreeSet<(u32, [i32; 3])>,
}

impl VoxelWorld {
    /// Fills a rectangular region `[min_xyz, max_xyz)` in `volume_id` with `material_id` and marks
    /// touched chunks dirty.
    pub fn fill_box(
        &mut self,
        volume_id: u32,
        min_xyz: [i32; 3],
        max_xyz: [i32; 3],
        material_id: u16,
    ) {
        for z in min_xyz[2]..max_xyz[2] {
            for y in min_xyz[1]..max_xyz[1] {
                for x in min_xyz[0]..max_xyz[0] {
                    self.set_voxel(volume_id, x, y, z, material_id);
                }
            }
        }
    }

    /// Sets a single voxel at integer coordinates `(x, y, z)` in `volume_id` and marks affected
    /// chunk (plus adjacent neighbor chunks on boundary edits) dirty.
    pub fn set_voxel(&mut self, volume_id: u32, x: i32, y: i32, z: i32, material_id: u16) {
        let cc = [
            x.div_euclid(VOXEL_CHUNK_EDGE),
            y.div_euclid(VOXEL_CHUNK_EDGE),
            z.div_euclid(VOXEL_CHUNK_EDGE),
        ];
        let lx = usize::try_from(x.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);
        let ly = usize::try_from(y.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);
        let lz = usize::try_from(z.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);

        let chunk = self.chunks.entry((volume_id, cc)).or_default();
        if chunk.get(lx, ly, lz) == material_id {
            return;
        }
        chunk.set(lx, ly, lz, material_id);
        self.mark_chunk_and_neighbors_dirty(volume_id, cc, lx, ly, lz);
    }

    /// Reads the voxel material at integer coordinates `(x, y, z)` (`0` if unallocated).
    pub fn get_voxel(&self, volume_id: u32, x: i32, y: i32, z: i32) -> u16 {
        let cc = [
            x.div_euclid(VOXEL_CHUNK_EDGE),
            y.div_euclid(VOXEL_CHUNK_EDGE),
            z.div_euclid(VOXEL_CHUNK_EDGE),
        ];
        let Some(chunk) = self.chunks.get(&(volume_id, cc)) else {
            return 0;
        };
        let lx = usize::try_from(x.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);
        let ly = usize::try_from(y.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);
        let lz = usize::try_from(z.rem_euclid(VOXEL_CHUNK_EDGE)).unwrap_or(0);
        chunk.get(lx, ly, lz)
    }

    /// Carves a spherical destruction crater centered at `(cx, cy, cz)` with radius `radius_m`,
    /// setting intersecting voxels to `0` (`Empty`).
    pub fn carve_sphere(&mut self, volume_id: u32, cx: f32, cy: f32, cz: f32, radius_m: f32) {
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return;
        }
        let r = radius_m.min(64.0);
        #[allow(clippy::cast_possible_truncation)]
        let min_x = (cx - r).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let max_x = (cx + r).ceil() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let min_y = (cy - r).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let max_y = (cy + r).ceil() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let min_z = (cz - r).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let max_z = (cz + r).ceil() as i32;

        let r_sq = r * r;
        for z in min_z..=max_z {
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    #[allow(clippy::cast_precision_loss)]
                    let dx = (x as f32 + 0.5) - cx;
                    #[allow(clippy::cast_precision_loss)]
                    let dy = (y as f32 + 0.5) - cy;
                    #[allow(clippy::cast_precision_loss)]
                    let dz = (z as f32 + 0.5) - cz;
                    if dx * dx + dy * dy + dz * dz <= r_sq {
                        self.set_voxel(volume_id, x, y, z, 0);
                    }
                }
            }
        }
    }

    fn mark_chunk_and_neighbors_dirty(
        &mut self,
        volume_id: u32,
        cc: [i32; 3],
        lx: usize,
        ly: usize,
        lz: usize,
    ) {
        self.dirty_chunks.insert((volume_id, cc));
        self.dirty_navmesh_tiles.insert((volume_id, cc));

        if lx == 0 {
            self.dirty_chunks
                .insert((volume_id, [cc[0] - 1, cc[1], cc[2]]));
        } else if lx == 15 {
            self.dirty_chunks
                .insert((volume_id, [cc[0] + 1, cc[1], cc[2]]));
        }
        if ly == 0 {
            self.dirty_chunks
                .insert((volume_id, [cc[0], cc[1] - 1, cc[2]]));
        } else if ly == 15 {
            self.dirty_chunks
                .insert((volume_id, [cc[0], cc[1] + 1, cc[2]]));
        }
        if lz == 0 {
            self.dirty_chunks
                .insert((volume_id, [cc[0], cc[1], cc[2] - 1]));
        } else if lz == 15 {
            self.dirty_chunks
                .insert((volume_id, [cc[0], cc[1], cc[2] + 1]));
        }
    }

    /// Generates an indexed binary-greedy triangle mesh for chunk `(volume_id, cc)` via
    /// `block-mesh-bgm`.
    pub fn mesh_chunk(&self, volume_id: u32, cc: [i32; 3]) -> ChunkMeshData {
        let Some(center) = self.chunks.get(&(volume_id, cc)) else {
            return ChunkMeshData::default();
        };
        if center.is_all_empty() {
            return ChunkMeshData::default();
        }

        let mut padded = [VaneVoxel(0); PaddedChunkShape::SIZE as usize];
        let base_x = cc[0] * VOXEL_CHUNK_EDGE;
        let base_y = cc[1] * VOXEL_CHUNK_EDGE;
        let base_z = cc[2] * VOXEL_CHUNK_EDGE;

        // Fast interior copy `[1..=16]^3`.
        for z in 0..16_u32 {
            for y in 0..16_u32 {
                for x in 0..16_u32 {
                    let mat = center.get(x as usize, y as usize, z as usize);
                    if mat != 0 {
                        let idx = PaddedChunkShape::linearize([x + 1, y + 1, z + 1]) as usize;
                        padded[idx] = VaneVoxel(mat);
                    }
                }
            }
        }

        // Sample 1-voxel neighbor border planes so faces flush against neighboring solid chunks
        // are culled properly.
        for pz in 0..18_u32 {
            for py in 0..18_u32 {
                for px in 0..18_u32 {
                    if (1..=16).contains(&px) && (1..=16).contains(&py) && (1..=16).contains(&pz) {
                        continue;
                    }
                    let wx = base_x + px.cast_signed() - 1;
                    let wy = base_y + py.cast_signed() - 1;
                    let wz = base_z + pz.cast_signed() - 1;
                    let mat = self.get_voxel(volume_id, wx, wy, wz);
                    if mat != 0 {
                        let idx = PaddedChunkShape::linearize([px, py, pz]) as usize;
                        padded[idx] = VaneVoxel(mat);
                    }
                }
            }
        }

        let faces = RIGHT_HANDED_Y_UP_CONFIG.faces;
        let mut buffer = BinaryGreedyQuadsBuffer::new();
        binary_greedy_quads(
            &padded,
            &PaddedChunkShape {},
            [0; 3],
            [17; 3],
            &faces,
            &mut buffer,
        );

        let total_quads = buffer.quads.num_quads();
        if total_quads == 0 {
            return ChunkMeshData::default();
        }

        let mut positions = Vec::with_capacity(total_quads * 4);
        let mut normals = Vec::with_capacity(total_quads * 4);
        let mut indices = Vec::with_capacity(total_quads * 2);

        for (group, face) in buffer.quads.groups.iter().zip(faces.iter()) {
            for quad in group {
                let base_vertex = u32::try_from(positions.len()).unwrap_or(0);
                let corners = face.quad_mesh_positions(quad, 1.0);
                let face_normals = face.quad_mesh_normals();
                for (c, n) in corners.into_iter().zip(face_normals) {
                    // Subtract 1.0 padded border offset so vertices sit strictly inside [0.0, 16.0].
                    positions.push(Vec3::new(c[0] - 1.0, c[1] - 1.0, c[2] - 1.0));
                    normals.push(Vec3::from_array(n));
                }
                let qidx = face.quad_mesh_indices(base_vertex);
                indices.push([qidx[0], qidx[1], qidx[2]]);
                indices.push([qidx[3], qidx[4], qidx[5]]);
            }
        }

        ChunkMeshData {
            positions,
            normals,
            indices,
        }
    }

    /// Remeshes all dirty chunks via `block-mesh-bgm` and incrementally swaps static `oxijolt`
    /// triangle-mesh colliders in `physics`. Returns the number of chunks rebuilt.
    pub fn remesh_dirty_chunks(&mut self, physics: &mut VanePhysicsWorld) -> usize {
        let dirty: Vec<(u32, [i32; 3])> =
            std::mem::take(&mut self.dirty_chunks).into_iter().collect();
        let mut rebuilt = 0_usize;

        for key @ (volume_id, cc) in dirty {
            let mesh = self.mesh_chunk(volume_id, cc);
            if let Some(old_id) = self.active_colliders.remove(&key) {
                let _ = physics.remove_body(old_id);
            }

            if mesh.indices.is_empty() {
                self.meshes.remove(&key);
            } else {
                let logical_id = chunk_collider_logical_id(volume_id, cc);
                let origin = DVec3::new(
                    f64::from(cc[0] * VOXEL_CHUNK_EDGE),
                    f64::from(cc[1] * VOXEL_CHUNK_EDGE),
                    f64::from(cc[2] * VOXEL_CHUNK_EDGE),
                );
                if physics
                    .spawn_static_trimesh(
                        logical_id,
                        origin,
                        &mesh.positions,
                        &mesh.indices,
                        0.7,
                        0.1,
                    )
                    .is_ok()
                {
                    self.active_colliders.insert(key, logical_id);
                }
                self.meshes.insert(key, mesh);
            }
            rebuilt += 1;
        }

        rebuilt
    }

    /// Drains chunk coordinates dirtied since the previous navmesh update pass.
    pub fn drain_dirty_navmesh_tiles(&mut self) -> Vec<(u32, [i32; 3])> {
        std::mem::take(&mut self.dirty_navmesh_tiles)
            .into_iter()
            .collect()
    }
}

fn chunk_collider_logical_id(volume_id: u32, cc: [i32; 3]) -> u64 {
    let mut hash = u64::from(volume_id).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^= u64::from(cc[0].cast_unsigned()).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash = hash.rotate_left(17);
    hash ^= u64::from(cc[1].cast_unsigned()).wrapping_mul(0x94D0_49BB_1331_11EB);
    hash = hash.rotate_left(19);
    hash ^= u64::from(cc[2].cast_unsigned());
    VOXEL_COLLIDER_ID_BASE | (hash & 0x0FFF_FFFF_FFFF_FFFF)
}

/// Plugin registering [`VoxelWorld`] and automatic dirty-chunk remesh + collider swap in `Update`.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneVoxelPlugin;

impl Plugin for VaneVoxelPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VoxelWorld>()
            .add_systems(Update, remesh_dirty_voxel_chunks_system);
    }
}

fn remesh_dirty_voxel_chunks_system(
    mut voxels: ResMut<VoxelWorld>,
    mut physics: ResMut<VanePhysicsWorld>,
) {
    if !voxels.dirty_chunks.is_empty() {
        let _ = voxels.remesh_dirty_chunks(&mut physics);
    }
}
