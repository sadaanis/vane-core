//! `bevy_rerecast 0.6.1` Recast navmesh orchestration & dynamic obstacle/destruction carving.

use std::collections::BTreeSet;

use bevy::prelude::*;
use bevy_rerecast::{Mesh3dBackendPlugin, RerecastPlugin, prelude::*};
use glam::Vec3;

/// Registered dynamic obstacle or destructible footprint tracked for incremental navmesh invalidation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicObstacleCarver {
    /// Logical entity identifier owning this obstacle.
    pub entity_id: u64,
    /// Center position `(x, y, z)` in meters.
    pub center: Vec3,
    /// Bounding half-extents `(hx, hy, hz)` in meters.
    pub half_extents: Vec3,
}

/// Resource tracking Recast navmesh tile invalidations driven by terrain edits, building
/// placement, or `vane-gameplay-kit` voxel destruction.
#[derive(Resource, Debug, Default, Clone)]
pub struct NavmeshTileRegistry {
    /// Uniform tile edge size in meters (`32.0 m` fits 4x4 inside a `128 m` spatial cell).
    pub tile_edge_m: f32,
    /// Currently queued navmesh tile coordinates `[tx, tz]` requiring async Recast rebuild.
    pub dirty_tiles: BTreeSet<[i32; 2]>,
    /// Tiles that have completed Recast generation.
    pub built_tiles: BTreeSet<[i32; 2]>,
}

impl NavmeshTileRegistry {
    /// Creates a registry with explicit Recast tile size in meters.
    pub const fn with_tile_edge(tile_edge_m: f32) -> Self {
        Self {
            tile_edge_m,
            dirty_tiles: BTreeSet::new(),
            built_tiles: BTreeSet::new(),
        }
    }

    fn edge(&self) -> f32 {
        if self.tile_edge_m > 1.0 {
            self.tile_edge_m
        } else {
            32.0
        }
    }

    /// Marks all navmesh tiles intersecting a placed/destroyed obstacle AABB as dirty.
    pub fn mark_obstacle_dirty(&mut self, obstacle: &DynamicObstacleCarver) {
        let edge = self.edge();
        let min_x = obstacle.center.x - obstacle.half_extents.x;
        let max_x = obstacle.center.x + obstacle.half_extents.x;
        let min_z = obstacle.center.z - obstacle.half_extents.z;
        let max_z = obstacle.center.z + obstacle.half_extents.z;

        #[allow(clippy::cast_possible_truncation)]
        let tx0 = (min_x / edge).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let tx1 = (max_x / edge).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let tz0 = (min_z / edge).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let tz1 = (max_z / edge).floor() as i32;

        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                self.dirty_tiles.insert([tx, tz]);
            }
        }
    }

    /// Marks a specific tile coordinate `[tx, tz]` dirty (e.g. from voxel crater notification).
    pub fn mark_tile_dirty(&mut self, tile: [i32; 2]) {
        self.dirty_tiles.insert(tile);
    }

    /// Drains pending dirty tiles and records them into `built_tiles` after rebuild.
    pub fn flush_rebuilt_tiles(&mut self) -> Vec<[i32; 2]> {
        let rebuilt: Vec<[i32; 2]> = std::mem::take(&mut self.dirty_tiles).into_iter().collect();
        for &tile in &rebuilt {
            self.built_tiles.insert(tile);
        }
        rebuilt
    }
}

/// Plugin configuring `bevy_rerecast::NavmeshPlugins`, `Mesh3dBackendPlugin`, and
/// [`NavmeshTileRegistry`].
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneNavmeshPlugin;

impl Plugin for VaneNavmeshPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NavmeshTileRegistry>();
        if !app.is_plugin_added::<RerecastPlugin>() {
            app.add_plugins((NavmeshPlugins::default(), Mesh3dBackendPlugin::default()));
        }
    }
}
