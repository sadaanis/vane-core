//! Terrain & World-Building MCP tools (`terrain_sculpt_stamp`, `terrain_apply_erosion`,
//! `terrain_carve_spline`, `terrain_cut_cave_hole`) driving `vane-terrain` with Undo support.

use glam::{Vec2, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use vane_studio_app::{StudioUndoStack, UndoEntry};
use vane_terrain::{
    SplineCarveKind, TerrainCell128, TerrainSpline, TerrainStamp, TerrainStampKind,
    apply_hydraulic_erosion, apply_stamp, apply_thermal_erosion,
};

/// Parameters for `terrain_sculpt_stamp`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SculptStampArgs {
    /// Operation (`"raise"`, `"lower"`, `"flatten"`, `"crater"`).
    pub kind: String,
    /// Cell-local `[x, z]` center inside `[0, 128] m`.
    pub center_xz: [f32; 2],
    /// Stamp radius in meters.
    pub radius_m: f32,
    /// Elevation delta or flatten strength.
    pub strength: f32,
    /// Target elevation when `kind == "flatten"`.
    pub target_y_m: Option<f32>,
}

/// Parameters for `terrain_cut_cave_hole`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CaveHoleArgs {
    /// Cell-local `[x, z]` center inside `[0, 128] m`.
    pub center_xz: [f32; 2],
    /// Cave opening radius in meters.
    pub radius_m: f32,
    /// True opens hole; false fills hole.
    pub is_hole: bool,
}

/// Parameters for `terrain_carve_spline`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CarveSplineArgs {
    /// Ordered 3D control points `(x, y, z)` in cell-local meters.
    pub control_points: Vec<[f32; 3]>,
    /// Flat core half-width in meters.
    pub half_width_m: f32,
    /// Shoulder blend width in meters.
    pub shoulder_m: f32,
    /// Optional river channel depth (`0` = road grading).
    pub river_depth_m: u16,
}

/// Applies a sculpting brush stamp onto `cell` and records height deltas into `undo`.
pub fn terrain_sculpt_stamp(
    cell: &mut TerrainCell128,
    undo: &mut StudioUndoStack,
    args: &SculptStampArgs,
) -> f32 {
    let before_center = cell.sample_height(args.center_xz[0], args.center_xz[1]);
    let kind = match args.kind.as_str() {
        "lower" => TerrainStampKind::Lower,
        "flatten" => TerrainStampKind::Flatten {
            target_y_m: args.target_y_m.unwrap_or(before_center),
        },
        "crater" => TerrainStampKind::Crater,
        _ => TerrainStampKind::Raise,
    };
    apply_stamp(
        cell,
        &TerrainStamp {
            center_xz: Vec2::from_array(args.center_xz),
            radius_m: args.radius_m,
            strength: args.strength,
            kind,
        },
    );
    let after_center = cell.sample_height(args.center_xz[0], args.center_xz[1]);
    undo.record_entry(UndoEntry {
        target_key: format!("terrain:{:?}.stamp", cell.cell_coord),
        before_json: json!(before_center),
        after_json: json!(after_center),
    });
    after_center
}

/// Runs thermal + hydraulic erosion passes over `cell` and records an [`UndoEntry`].
pub fn terrain_apply_erosion(
    cell: &mut TerrainCell128,
    undo: &mut StudioUndoStack,
    iterations: usize,
    droplets: usize,
) -> f32 {
    let before_h = cell.sample_height(64.0, 64.0);
    apply_thermal_erosion(cell, 0.35, iterations.clamp(1, 32));
    apply_hydraulic_erosion(cell, droplets.clamp(16, 2_000), 42);
    let after_h = cell.sample_height(64.0, 64.0);
    undo.record_entry(UndoEntry {
        target_key: format!("terrain:{:?}.erosion", cell.cell_coord),
        before_json: json!(before_h),
        after_json: json!(after_h),
    });
    after_h
}

/// Cuts or seals a cave/tunnel hole in `cell.hole_mask`.
pub fn terrain_cut_cave_hole(
    cell: &mut TerrainCell128,
    undo: &mut StudioUndoStack,
    args: &CaveHoleArgs,
) {
    cell.set_hole_circle(
        args.center_xz[0],
        args.center_xz[1],
        args.radius_m,
        args.is_hole,
    );
    undo.record_entry(UndoEntry {
        target_key: format!("terrain:{:?}.hole", cell.cell_coord),
        before_json: json!(!args.is_hole),
        after_json: json!(args.is_hole),
    });
}

/// Carves a road or river spline across `cell`.
pub fn terrain_carve_spline(
    cell: &mut TerrainCell128,
    undo: &mut StudioUndoStack,
    args: &CarveSplineArgs,
) {
    let spline = TerrainSpline {
        control_points: args
            .control_points
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect(),
        half_width_m: args.half_width_m,
        shoulder_m: args.shoulder_m,
        kind: if args.river_depth_m > 0 {
            SplineCarveKind::River {
                channel_depth_m: args.river_depth_m,
            }
        } else {
            SplineCarveKind::Road
        },
    };
    spline.carve_into_cell(cell, None, 2);
    undo.record_entry(UndoEntry {
        target_key: format!("terrain:{:?}.spline", cell.cell_coord),
        before_json: json!(null),
        after_json: json!(args.control_points.len()),
    });
}
