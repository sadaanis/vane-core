//! On-demand 4 km `oxijolt` triangle-mesh terrain patch streaming around low-flying ships.

use std::collections::BTreeMap;

use glam::{DVec3, Vec3};
use vane_physics::VanePhysicsWorld;

use crate::PlanetError;
use crate::cubesphere::{PlanetTerrainSpec, eval_surface_height_m};

/// Default edge length of a streamed planetary terrain collision patch (`4,000 m`).
pub const PHYSICS_PATCH_SIZE_M: f32 = 4_000.0;

/// Default altitude above surface below which terrain physics patches stream in (`6,000 m`).
pub const PHYSICS_PATCH_ACTIVATION_ALT_M: f64 = 6_000.0;

/// Configuration for [`PlanetaryPhysicsPatchStreamer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsPatchConfig {
    /// Edge length of each streamed patch in meters (default `4_000.0 m`).
    pub patch_size_m: f32,
    /// Grid vertex count along each patch axis (default `65` -> `64 x 64 x 2 = 8,192` triangles).
    pub grid_res: u32,
    /// Altitude above mean planet radius at which patches stream in (`6,000.0 m`).
    pub activation_altitude_m: f64,
    /// Minimum logical ID base reserved for streamed terrain patch bodies.
    pub logical_id_base: u64,
}

impl Default for PhysicsPatchConfig {
    fn default() -> Self {
        Self {
            patch_size_m: PHYSICS_PATCH_SIZE_M,
            grid_res: 65,
            activation_altitude_m: PHYSICS_PATCH_ACTIVATION_ALT_M,
            logical_id_base: 900_000_000,
        }
    }
}

/// Active 4 km terrain physics patch registered in `VanePhysicsWorld`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PatchKey {
    /// Dominant cube-axis tangent slot (`0..=5`).
    pub axis_slot: u8,
    /// Quantized tangent grid index X.
    pub cell_x: i32,
    /// Quantized tangent grid index Z.
    pub cell_z: i32,
}

/// Streams a local 4 km `oxijolt` triangle-mesh terrain patch around low-flying ships and evicts it
/// cleanly when ships return to zero-G orbital flight.
#[derive(Debug)]
pub struct PlanetaryPhysicsPatchStreamer {
    spec: PlanetTerrainSpec,
    planet_center: DVec3,
    config: PhysicsPatchConfig,
    active_patches: BTreeMap<PatchKey, u64>,
    next_logical_id: u64,
}

impl PlanetaryPhysicsPatchStreamer {
    /// Creates a terrain collision patch streamer for `spec` centered at `planet_center`.
    pub fn new(spec: PlanetTerrainSpec, planet_center: DVec3, config: PhysicsPatchConfig) -> Self {
        Self {
            spec,
            planet_center,
            config,
            active_patches: BTreeMap::new(),
            next_logical_id: config.logical_id_base,
        }
    }

    /// Returns the number of currently resident `oxijolt` terrain patches.
    pub fn active_patch_count(&self) -> usize {
        self.active_patches.len()
    }

    /// Updates streamed terrain collision patches for `observer_world_pos` inside `physics`.
    ///
    /// Returns `(spawned_count, evicted_count)`.
    ///
    /// # Errors
    /// Returns [`PlanetError::Physics`] if `oxijolt` rejects mesh creation or body removal.
    #[allow(clippy::cast_possible_truncation)]
    pub fn update_for_observer(
        &mut self,
        observer_world_pos: DVec3,
        physics: &mut VanePhysicsWorld,
    ) -> Result<(usize, usize), PlanetError> {
        let rel = observer_world_pos - self.planet_center;
        let dist = rel.length();
        let altitude_m = dist - f64::from(self.spec.radius_m);

        if altitude_m > self.config.activation_altitude_m || dist < 1.0 {
            let evicted = self.evict_all(physics)?;
            return Ok((0, evicted));
        }

        let dir = (rel / dist).as_vec3();
        let key = quantize_dir_to_patch(dir);

        // Keep only the current active patch (evict stale patches when flying to a new patch).
        let mut evicted = 0usize;
        let stale: Vec<PatchKey> = self
            .active_patches
            .keys()
            .copied()
            .filter(|k| *k != key)
            .collect();
        for k in stale {
            if let Some(id) = self.active_patches.remove(&k) {
                physics.remove_body(id)?;
                evicted += 1;
            }
        }

        if self.active_patches.contains_key(&key) {
            return Ok((0, evicted));
        }

        let (anchor_offset, verts, tris) = build_tangent_patch_mesh(
            &self.spec,
            patch_center_dir(key),
            self.config.patch_size_m,
            self.config.grid_res,
        );
        let logical_id = self.next_logical_id;
        self.next_logical_id += 1;
        physics.spawn_static_trimesh(
            logical_id,
            self.planet_center + anchor_offset,
            &verts,
            &tris,
            0.75,
            0.15,
        )?;
        self.active_patches.insert(key, logical_id);
        Ok((1, evicted))
    }

    /// Evicts all resident terrain patches from `physics`.
    ///
    /// # Errors
    /// Returns [`PlanetError::Physics`] if body removal fails.
    pub fn evict_all(&mut self, physics: &mut VanePhysicsWorld) -> Result<usize, PlanetError> {
        let mut count = 0usize;
        let ids: Vec<u64> = self.active_patches.values().copied().collect();
        self.active_patches.clear();
        for id in ids {
            physics.remove_body(id)?;
            count += 1;
        }
        Ok(count)
    }
}

fn dominant_axis_slot(dir: Vec3) -> u8 {
    let a = dir.abs();
    if a.x >= a.y && a.x >= a.z {
        u8::from(dir.x < 0.0)
    } else if a.y >= a.x && a.y >= a.z {
        2 + u8::from(dir.y < 0.0)
    } else {
        4 + u8::from(dir.z < 0.0)
    }
}

fn axis_basis(slot: u8) -> (Vec3, Vec3, Vec3) {
    match slot {
        0 => (Vec3::X, Vec3::Z, Vec3::Y),
        1 => (Vec3::NEG_X, Vec3::NEG_Z, Vec3::Y),
        2 => (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        3 => (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        4 => (Vec3::Z, Vec3::X, Vec3::Y),
        _ => (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
    }
}

#[allow(clippy::cast_possible_truncation)]
fn quantize_dir_to_patch(dir: Vec3) -> PatchKey {
    let slot = dominant_axis_slot(dir);
    let (_up, right, forward) = axis_basis(slot);
    // 8 quantized cells across each hemisphere face (`~2,000 m` step for 4 km overlapping patch).
    let qx = (dir.dot(right) * 4.0).round() as i32;
    let qz = (dir.dot(forward) * 4.0).round() as i32;
    PatchKey {
        axis_slot: slot,
        cell_x: qx,
        cell_z: qz,
    }
}

#[allow(clippy::cast_precision_loss)]
fn patch_center_dir(key: PatchKey) -> Vec3 {
    let (up, right, forward) = axis_basis(key.axis_slot);
    let tx = key.cell_x as f32 / 4.0;
    let tz = key.cell_z as f32 / 4.0;
    (up + right * tx + forward * tz).normalize()
}

/// Builds a local `patch_size_m x patch_size_m` curved spherical terrain triangle mesh whose
/// vertices are centered around `anchor_offset` (so local shape coordinates always remain within
/// `[-patch_size_m, +patch_size_m]` well inside `oxijolt` shape extent limits even on 16 km+ planets).
#[allow(clippy::cast_precision_loss)]
pub fn build_tangent_patch_mesh(
    spec: &PlanetTerrainSpec,
    center_dir: Vec3,
    patch_size_m: f32,
    grid_res: u32,
) -> (DVec3, Vec<Vec3>, Vec<[u32; 3]>) {
    let n = grid_res.max(2);
    let up = center_dir.normalize();
    let anchor_offset = up.as_dvec3() * f64::from(spec.radius_m);
    let ref_axis = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let tangent_u = ref_axis.cross(up).normalize();
    let tangent_v = up.cross(tangent_u).normalize();

    let half = patch_size_m * 0.5;
    let denom = (n - 1) as f32;
    let mut vertices = Vec::with_capacity((n * n) as usize);

    for iy in 0..n {
        let fy = (iy as f32 / denom) * 2.0 - 1.0;
        for ix in 0..n {
            let fx = (ix as f32 / denom) * 2.0 - 1.0;
            let arc_dir = (up * spec.radius_m + tangent_u * (fx * half) + tangent_v * (fy * half))
                .normalize();
            let h = eval_surface_height_m(spec, arc_dir);
            let world_rel = arc_dir.as_dvec3() * f64::from(spec.radius_m + h);
            vertices.push((world_rel - anchor_offset).as_vec3());
        }
    }

    let mut triangles = Vec::with_capacity(((n - 1) * (n - 1) * 2) as usize);
    for iy in 0..(n - 1) {
        for ix in 0..(n - 1) {
            let i00 = iy * n + ix;
            let i10 = i00 + 1;
            let i01 = i00 + n;
            let i11 = i01 + 1;
            triangles.push([i00, i10, i11]);
            triangles.push([i00, i11, i01]);
        }
    }
    (anchor_offset, vertices, triangles)
}
