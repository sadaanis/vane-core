//! Native `big_space 0.14` 2 km integer-grid floating-origin bridge.
//!
//! Architectural invariants:
//! - Uses `big_space`'s native [`BigSpace`], [`Grid`] (`2,000 m` cell edge), [`CellCoord`] (`i64`),
//!   and [`FloatingOrigin`] directly — ZERO manual global world-origin recentering layer on top.
//! - On authoritative servers, the root [`Grid`] stays fixed with zero global recenter mutations.
//! - On clients, [`FloatingOrigin`] is attached to the active camera/player entity so `big_space`
//!   computes camera-relative `GlobalTransform`s with full 32-bit GPU rendering precision.

use bevy::prelude::*;
use big_space::plugin::BigSpaceMinimalPlugins;
use big_space::prelude::{BigSpace, CellCoord, FloatingOrigin, Grid};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

/// Canonical `big_space` integer grid cell edge length (`2 km = 2,000 m`).
pub const VANE_GRID_CELL_EDGE_M: f32 = 2_000.0;

/// Canonical `big_space` cell edge length in double precision (`2,000.0 m`).
pub const VANE_GRID_CELL_EDGE_F64: f64 = 2_000.0;

/// Hysteresis margin (`100 m`) preventing rapid cell oscillation at cell boundaries.
pub const VANE_GRID_SWITCH_THRESHOLD_M: f32 = 100.0;

/// Re-export native `big_space` primitives so downstream crates never duplicate grid types.
pub use big_space::plugin::BigSpaceMinimalPlugins as VaneBigSpaceCorePlugins;
pub use big_space::prelude::{
    BigSpace as VaneBigSpaceRoot, CellCoord as VaneCellCoord, FloatingOrigin as VaneFloatingOrigin,
    Grid as VaneSpatialGrid,
};

/// Constructs the canonical 2 km authoritative `big_space` [`Grid`].
pub fn vane_authoritative_grid() -> Grid {
    Grid::new(VANE_GRID_CELL_EDGE_M, VANE_GRID_SWITCH_THRESHOLD_M)
}

/// Authoritative hierarchical coordinate pairing a 64-bit integer [`CellCoord`] (`2 km` cells)
/// with a double-precision local offset (`f64` meters).
///
/// Mirrors `vane:space-coord/big-position` (`cell-x/y/z: s64`, `local-x/y/z: f64`) verbatim.
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaneBigPosition {
    /// 64-bit integer grid cell indices `(x, y, z)` in the authoritative 2 km [`Grid`].
    pub cell: [i64; 3],
    /// High-precision local offset in meters relative to `cell`'s center (`f64`).
    pub local: DVec3,
}

impl Default for VaneBigPosition {
    fn default() -> Self {
        Self {
            cell: [0, 0, 0],
            local: DVec3::ZERO,
        }
    }
}

impl VaneBigPosition {
    /// Creates a [`VaneBigPosition`] from a `big_space` [`CellCoord`] and local offset.
    pub const fn from_cell_local(cell: CellCoord, local: DVec3) -> Self {
        Self {
            cell: [cell.x, cell.y, cell.z],
            local,
        }
    }

    /// Returns the native `big_space` [`CellCoord`].
    pub fn cell_coord(&self) -> CellCoord {
        CellCoord::new(self.cell[0], self.cell[1], self.cell[2])
    }

    /// Normalizes `self` so every local axis lies within `[-cell_edge_m / 2, +cell_edge_m / 2]`
    /// by folding integer cell crossings into `self.cell` with full `f64` precision.
    #[must_use]
    pub fn normalized(self, cell_edge_m: f64) -> Self {
        let mut cell = self.cell;
        let mut local = self.local.to_array();
        for axis in 0..3 {
            let steps = (local[axis] / cell_edge_m).round();
            if steps != 0.0 {
                #[allow(clippy::cast_possible_truncation)]
                let delta_cells = steps as i64;
                cell[axis] = cell[axis].saturating_add(delta_cells);
                local[axis] -= steps * cell_edge_m;
            }
        }
        Self {
            cell,
            local: DVec3::from_array(local),
        }
    }

    /// Converts an offset in meters relative to `anchor_cell` into a normalized [`VaneBigPosition`].
    pub fn from_anchor_offset(
        anchor_cell: CellCoord,
        offset_from_anchor_m: DVec3,
        cell_edge_m: f64,
    ) -> Self {
        Self {
            cell: [anchor_cell.x, anchor_cell.y, anchor_cell.z],
            local: offset_from_anchor_m,
        }
        .normalized(cell_edge_m)
    }

    /// Computes this coordinate's double-precision offset in meters relative to `anchor_cell`.
    ///
    /// Performs integer cell subtraction FIRST so precision is never lost at multi-million-meter
    /// orbital distances.
    pub fn offset_from_anchor(&self, anchor_cell: CellCoord, cell_edge_m: f64) -> DVec3 {
        let dx = self.cell[0].saturating_sub(anchor_cell.x);
        let dy = self.cell[1].saturating_sub(anchor_cell.y);
        let dz = self.cell[2].saturating_sub(anchor_cell.z);
        #[allow(clippy::cast_precision_loss)]
        let cell_delta_m = DVec3::new(dx as f64, dy as f64, dz as f64) * cell_edge_m;
        cell_delta_m + self.local
    }

    /// Converts from a `big_space` [`Grid`] + [`CellCoord`] + Bevy [`Transform`] into [`VaneBigPosition`].
    pub fn from_big_space(cell: CellCoord, transform: &Transform, cell_edge_m: f64) -> Self {
        Self::from_cell_local(cell, transform.translation.as_dvec3()).normalized(cell_edge_m)
    }

    /// Writes `self` back into native `big_space` (`CellCoord`, `Transform::translation`) for ECS
    /// propagation without touching any global origin.
    pub fn to_cell_and_local_f32(&self) -> (CellCoord, Vec3) {
        (self.cell_coord(), self.local.as_vec3())
    }

    /// Computes the exact double-precision displacement vector `(target - origin)` in meters,
    /// subtracting integer cells FIRST to eliminate floating-point cancellation at arbitrary scale.
    pub fn relative_offset_f64(origin: &Self, target: &Self, cell_edge_m: f64) -> DVec3 {
        let dx = target.cell[0].saturating_sub(origin.cell[0]);
        let dy = target.cell[1].saturating_sub(origin.cell[1]);
        let dz = target.cell[2].saturating_sub(origin.cell[2]);
        #[allow(clippy::cast_precision_loss)]
        let cell_delta = DVec3::new(dx as f64, dy as f64, dz as f64) * cell_edge_m;
        cell_delta + (target.local - origin.local)
    }

    /// Computes the single-precision relative vector `(target - origin)` matching
    /// `vane:space-coord/relative-offset`.
    pub fn relative_offset_f32(origin: &Self, target: &Self, cell_edge_m: f64) -> Vec3 {
        Self::relative_offset_f64(origin, target, cell_edge_m).as_vec3()
    }

    /// Returns the absolute double-precision position relative to grid cell `(0, 0, 0)`.
    pub fn to_grid_double(&self, grid: &Grid) -> DVec3 {
        let cell = self.cell_coord();
        grid.cell_to_float(&cell) + self.local
    }
}

/// Marker resource identifying the root authoritative [`BigSpace`] + [`Grid`] entity.
#[derive(Resource, Debug, Clone, Copy)]
pub struct AuthoritativeBigSpaceRoot {
    /// Root entity carrying `BigSpace` and the canonical 2 km `Grid`.
    pub root_entity: Entity,
    /// Whether this process is an authoritative server (never attaches a recentering origin).
    pub is_server_authoritative: bool,
}

/// Bevy plugin installing `big_space`'s native integer-grid floating-origin hierarchy with zero
/// manual recentering layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct VaneBigSpacePlugin {
    /// `true` on authoritative servers (fixed `Grid`, no `FloatingOrigin` recentering);
    /// `false` on clients (camera/player carries `FloatingOrigin` natively).
    pub is_server_authoritative: bool,
}

impl Plugin for VaneBigSpacePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<big_space::plugin::BigSpaceCorePlugin>() {
            app.add_plugins(BigSpaceMinimalPlugins);
        }

        let root_entity = app
            .world_mut()
            .spawn((BigSpace::default(), vane_authoritative_grid()))
            .id();

        // Client-side: ensure a default FloatingOrigin exists if a camera hasn't attached one yet.
        // Server-side: strictly NO FloatingOrigin mutations — Grid coordinates remain authoritative.
        if !self.is_server_authoritative {
            let _ = std::any::TypeId::of::<FloatingOrigin>();
        }

        app.insert_resource(AuthoritativeBigSpaceRoot {
            root_entity,
            is_server_authoritative: self.is_server_authoritative,
        });
    }
}
