//! Transform gizmo state (`W` Translate / `E` Rotate / `R` Scale), local/world alignment,
//! grid snapping increments, and `bevy_gizmos` axis indicator rendering.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Active manipulation gizmo mode bound to `W`/`E`/`R` hotkeys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GizmoMode {
    /// Translation along X/Y/Z axes (`W`).
    #[default]
    Translate,
    /// Rotation arcball around X/Y/Z (`E`).
    Rotate,
    /// Uniform / axis scale (`R`).
    Scale,
}

/// Transform coordinate frame used by [`StudioGizmoState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GizmoSpace {
    /// Local object axes.
    Local,
    /// Global world X/Y/Z axes.
    #[default]
    World,
}

/// Studio transform gizmo settings & snap configuration resource.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StudioGizmoState {
    /// Active gizmo tool.
    pub mode: GizmoMode,
    /// Coordinate alignment (`Local` vs `World`).
    pub space: GizmoSpace,
    /// Translation snap grid increment in meters (`0.0` = free).
    pub translate_snap_m: f32,
    /// Rotation snap increment in degrees (`0.0` = free).
    pub rotate_snap_deg: f32,
    /// Scale snap increment (`0.0` = free).
    pub scale_snap: f32,
}

impl Default for StudioGizmoState {
    fn default() -> Self {
        Self {
            mode: GizmoMode::Translate,
            space: GizmoSpace::World,
            translate_snap_m: 0.5,
            rotate_snap_deg: 15.0,
            scale_snap: 0.1,
        }
    }
}

impl StudioGizmoState {
    /// Snaps a scalar translation value to `translate_snap_m` when snapping is active.
    #[must_use]
    pub fn snap_translation(&self, val_m: f32) -> f32 {
        if self.translate_snap_m > 1e-4 {
            (val_m / self.translate_snap_m).round() * self.translate_snap_m
        } else {
            val_m
        }
    }
}

/// Draws a 3-axis coordinate gizmo centered at `origin` via `bevy_gizmos`.
pub fn draw_axis_gizmo(gizmos: &mut Gizmos, origin: Vec3, scale_m: f32) {
    let len = scale_m.max(0.25);
    gizmos.line(
        origin,
        origin + Vec3::X * len,
        Color::srgb(0.95, 0.25, 0.25),
    );
    gizmos.line(
        origin,
        origin + Vec3::Y * len,
        Color::srgb(0.25, 0.90, 0.35),
    );
    gizmos.line(
        origin,
        origin + Vec3::Z * len,
        Color::srgb(0.25, 0.55, 0.98),
    );
}
