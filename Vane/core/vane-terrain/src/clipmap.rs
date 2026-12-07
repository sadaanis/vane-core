//! 128 m chunked CDLOD heightmap clipmaps with hole mask & `oxijolt` collider sync.

use bevy::prelude::*;
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use vane_physics::{PhysicsError, VanePhysicsWorld};

/// Fixed world edge size of one terrain heightmap cell (`128.0 m`, matching `VANE_GRID_CELL_EDGE_M`).
pub const TERRAIN_CELL_EDGE_M: f32 = 128.0;

/// Single `128 m x 128 m` chunked terrain heightmap cell with per-cell hole masking (for caves/tunnels).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerrainCell128 {
    /// Grid cell coordinates `(cx, cz)`.
    pub cell_coord: [i32; 2],
    /// Samples per edge (`grid_res >= 2`, typically `65` -> `64` quads at `2 m` spacing).
    pub grid_res: usize,
    /// Height values in meters ordered `z * grid_res + x`.
    pub heights: Vec<f32>,
    /// Per-quad hole mask (`(grid_res - 1)^2` entries; `true` omits visual + physics triangles).
    pub hole_mask: Vec<bool>,
}

impl TerrainCell128 {
    /// Creates a flat heightmap cell at elevation `base_height_m`.
    pub fn new_flat(cell_coord: [i32; 2], grid_res: usize, base_height_m: f32) -> Self {
        let res = grid_res.max(2);
        let quads = (res - 1) * (res - 1);
        Self {
            cell_coord,
            grid_res: res,
            heights: vec![base_height_m; res * res],
            hole_mask: vec![false; quads],
        }
    }

    /// World-space SW origin corner `(origin_x, origin_z)` in meters.
    pub fn origin_xz(&self) -> (f32, f32) {
        #[allow(clippy::cast_precision_loss)]
        {
            (
                (self.cell_coord[0] as f32) * TERRAIN_CELL_EDGE_M,
                (self.cell_coord[1] as f32) * TERRAIN_CELL_EDGE_M,
            )
        }
    }

    /// Physical distance in meters between adjacent height samples.
    pub fn sample_spacing_m(&self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        {
            TERRAIN_CELL_EDGE_M / ((self.grid_res - 1) as f32)
        }
    }

    /// Reads height at integer grid indices `(gx, gz)`.
    pub fn get_height(&self, gx: usize, gz: usize) -> f32 {
        let x = gx.min(self.grid_res - 1);
        let z = gz.min(self.grid_res - 1);
        self.heights[z * self.grid_res + x]
    }

    /// Writes height at integer grid indices `(gx, gz)`.
    pub fn set_height(&mut self, gx: usize, gz: usize, y_m: f32) {
        if gx < self.grid_res && gz < self.grid_res && y_m.is_finite() {
            self.heights[gz * self.grid_res + gx] = y_m;
        }
    }

    /// Bilinearly interpolates height at cell-local `(local_x, local_z)` inside `[0, 128] m`.
    pub fn sample_height(&self, local_x: f32, local_z: f32) -> f32 {
        let spacing = self.sample_spacing_m();
        #[allow(clippy::cast_precision_loss)]
        let max_g = (self.grid_res - 1) as f32;
        let col_pos = (local_x / spacing).clamp(0.0, max_g);
        let row_pos = (local_z / spacing).clamp(0.0, max_g);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x0 = (col_pos.floor() as usize).min(self.grid_res - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let z0 = (row_pos.floor() as usize).min(self.grid_res - 1);
        let x1 = (x0 + 1).min(self.grid_res - 1);
        let z1 = (z0 + 1).min(self.grid_res - 1);

        let tx = col_pos - col_pos.floor();
        let tz = row_pos - row_pos.floor();

        let h00 = self.get_height(x0, z0);
        let h10 = self.get_height(x1, z0);
        let h01 = self.get_height(x0, z1);
        let h11 = self.get_height(x1, z1);

        let a = h00 + (h10 - h00) * tx;
        let b = h01 + (h11 - h01) * tx;
        a + (b - a) * tz
    }

    /// Estimates surface unit normal at cell-local `(local_x, local_z)` via central differences.
    pub fn sample_normal(&self, local_x: f32, local_z: f32) -> Vec3 {
        let eps = self.sample_spacing_m() * 0.5;
        let h_l = self.sample_height(local_x - eps, local_z);
        let h_r = self.sample_height(local_x + eps, local_z);
        let h_d = self.sample_height(local_x, local_z - eps);
        let h_u = self.sample_height(local_x, local_z + eps);
        Vec3::new(h_l - h_r, 2.0 * eps, h_d - h_u).normalize_or(Vec3::Y)
    }

    /// Marks terrain quads within `radius_m` of cell-local `(cx, cz)` as cave/tunnel holes.
    pub fn set_hole_circle(&mut self, cx: f32, cz: f32, radius_m: f32, is_hole: bool) {
        let spacing = self.sample_spacing_m();
        let quads = self.grid_res - 1;
        let r_sq = radius_m.max(0.0) * radius_m.max(0.0);

        for qz in 0..quads {
            for qx in 0..quads {
                #[allow(clippy::cast_precision_loss)]
                let qcx = ((qx as f32) + 0.5) * spacing;
                #[allow(clippy::cast_precision_loss)]
                let qcz = ((qz as f32) + 0.5) * spacing;
                let dx = qcx - cx;
                let dz = qcz - cz;
                if dx * dx + dz * dz <= r_sq {
                    self.hole_mask[qz * quads + qx] = is_hole;
                }
            }
        }
    }

    /// Builds a cell-local triangle mesh `(vertices, triangles)` omitting masked hole quads.
    pub fn build_collider_mesh(&self) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let spacing = self.sample_spacing_m();
        let mut verts = Vec::with_capacity(self.grid_res * self.grid_res);
        for gz in 0..self.grid_res {
            for gx in 0..self.grid_res {
                #[allow(clippy::cast_precision_loss)]
                verts.push(Vec3::new(
                    (gx as f32) * spacing,
                    self.get_height(gx, gz),
                    (gz as f32) * spacing,
                ));
            }
        }

        let quads = self.grid_res - 1;
        let res_u32 = u32::try_from(self.grid_res).unwrap_or(2);
        let mut tris = Vec::with_capacity(quads * quads * 2);

        for qz in 0..quads {
            for qx in 0..quads {
                if self.hole_mask[qz * quads + qx] {
                    continue;
                }
                let row_u = u32::try_from(qz).unwrap_or(0);
                let col_u = u32::try_from(qx).unwrap_or(0);
                let i00 = row_u * res_u32 + col_u;
                let i10 = i00 + 1;
                let i01 = i00 + res_u32;
                let i11 = i01 + 1;

                tris.push([i00, i01, i10]);
                tris.push([i10, i01, i11]);
            }
        }
        (verts, tris)
    }

    /// Replaces or spawns this terrain cell's static `oxijolt` triangle-mesh collider at global
    /// `origin`.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if `oxijolt` fails removing or creating the static trimesh.
    pub fn sync_to_oxijolt(
        &self,
        logical_id: u64,
        physics: &mut VanePhysicsWorld,
    ) -> Result<(), PhysicsError> {
        let _ = physics.remove_body(logical_id);
        let (verts, tris) = self.build_collider_mesh();
        if tris.is_empty() {
            return Ok(());
        }
        let (ox, oz) = self.origin_xz();
        physics.spawn_static_trimesh(
            logical_id,
            DVec3::new(f64::from(ox), 0.0, f64::from(oz)),
            &verts,
            &tris,
            0.85,
            0.05,
        )?;
        Ok(())
    }
}
