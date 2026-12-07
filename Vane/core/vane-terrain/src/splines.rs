//! Catmull-Rom road & river spline carving across terrain cells and PBR splatmaps.

use glam::{Vec2, Vec3};

use crate::clipmap::TerrainCell128;
use crate::splatmap::TerrainSplatCell;

/// Terrain spline carving topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplineCarveKind {
    /// Graded flat road corridor (`blends elevation smoothly + paints gravel/asphalt splat`).
    Road,
    /// Incised riverbed channel carving down below spline elevation + painting river cobble.
    River {
        /// Maximum channel depth at centerline in meters.
        channel_depth_m: u16,
    },
}

/// Parametric Catmull-Rom spline cutting a continuous road or river through a `TerrainCell128`.
#[derive(Debug, Clone)]
pub struct TerrainSpline {
    /// Cell-local 3D control points `(x, elevation_y, z)` in meters (minimum 2 points).
    pub control_points: Vec<Vec3>,
    /// Flat core half-width in meters.
    pub half_width_m: f32,
    /// Smooth shoulder blend width outside `half_width_m` in meters.
    pub shoulder_m: f32,
    /// Road grading vs incised river channel.
    pub kind: SplineCarveKind,
}

impl TerrainSpline {
    /// Evaluates a point on the Catmull-Rom spline for normalized parameter `t in [0.0, 1.0]`.
    pub fn sample_catmull_rom(&self, t: f32) -> Vec3 {
        if self.control_points.is_empty() {
            return Vec3::ZERO;
        }
        if self.control_points.len() == 1 {
            return self.control_points[0];
        }
        let segs = self.control_points.len() - 1;
        #[allow(clippy::cast_precision_loss)]
        let scaled = t.clamp(0.0, 1.0) * (segs as f32);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let seg = (scaled.floor() as usize).min(segs - 1);
        #[allow(clippy::cast_precision_loss)]
        let u = (scaled - (seg as f32)).clamp(0.0, 1.0);

        let p0 = if seg == 0 {
            self.control_points[0]
        } else {
            self.control_points[seg - 1]
        };
        let p1 = self.control_points[seg];
        let p2 = self.control_points[seg + 1];
        let p3 = if seg + 2 < self.control_points.len() {
            self.control_points[seg + 2]
        } else {
            self.control_points[seg + 1]
        };

        let u2 = u * u;
        let u3 = u2 * u;
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3)
    }

    /// Carves the spline into `cell` and optionally paints `target_layer` on `splat`.
    pub fn carve_into_cell(
        &self,
        cell: &mut TerrainCell128,
        mut splat: Option<&mut TerrainSplatCell>,
        target_layer: usize,
    ) {
        if self.control_points.len() < 2 {
            return;
        }
        let samples: Vec<Vec3> = (0..=64_u16)
            .map(|i| self.sample_catmull_rom(f32::from(i) / 64.0))
            .collect();

        let spacing = cell.sample_spacing_m();
        let total_w = self.half_width_m.max(0.5) + self.shoulder_m.max(0.5);

        for gz in 0..cell.grid_res {
            for gx in 0..cell.grid_res {
                #[allow(clippy::cast_precision_loss)]
                let px = (gx as f32) * spacing;
                #[allow(clippy::cast_precision_loss)]
                let pz = (gz as f32) * spacing;
                let p_xz = Vec2::new(px, pz);

                let (min_dist, spline_y) = closest_sample_xz(&samples, p_xz);
                if min_dist >= total_w {
                    continue;
                }

                let t = if min_dist <= self.half_width_m {
                    1.0
                } else {
                    let s = (min_dist - self.half_width_m) / self.shoulder_m.max(0.5);
                    1.0 - s * s * (3.0 - 2.0 * s)
                };

                let target_y = match self.kind {
                    SplineCarveKind::Road => spline_y,
                    SplineCarveKind::River { channel_depth_m } => {
                        let depth = f32::from(channel_depth_m);
                        let profile = (1.0 - (min_dist / total_w).powi(2)).max(0.0);
                        spline_y - depth * profile
                    }
                };

                let cur = cell.get_height(gx, gz);
                cell.set_height(gx, gz, cur + (target_y - cur) * t);

                if let Some(ref mut sp) = splat
                    && t > 0.25
                {
                    sp.paint_brush(px, pz, target_layer, spacing * 1.5, t);
                }
            }
        }
    }
}

fn closest_sample_xz(samples: &[Vec3], p: Vec2) -> (f32, f32) {
    let mut best_dist_sq = f32::MAX;
    let mut best_y = 0.0_f32;
    for s in samples {
        let d_sq = Vec2::new(s.x, s.z).distance_squared(p);
        if d_sq < best_dist_sq {
            best_dist_sq = d_sq;
            best_y = s.y;
        }
    }
    (best_dist_sq.sqrt(), best_y)
}
