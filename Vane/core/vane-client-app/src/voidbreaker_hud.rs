//! Aerospace vector visor HUD, 3D elliptical tactical radar, world-projected
//! celestial targeting brackets, interactive `Tab` Star Map / Hyperdrive plotter,
//! and toggleable `H` controls reference for *Vane: Voidbreaker*.

use bevy_egui::egui;
use vane_branding::tokens::{ACCENT_HOVER, ACCENT_PRIMARY};
use vane_ui_theme::fonts::{heading, mono_metric, muted};
use vane_ui_theme::{
    COLOR_ACCENT_HOVER, COLOR_ACCENT_PRIMARY, COLOR_BG_ELEVATED, COLOR_STATUS_ERR, COLOR_STATUS_OK,
    COLOR_STATUS_WARN, COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY, CORNER_CARD, HAIRLINE_STROKE,
};

use crate::voidbreaker_play::{SpeedTier, VoidbreakerArenaState};
use crate::voidbreaker_sector::VoidbreakerSectorState;
use crate::voidbreaker_universe::{AU_METERS, CelestialKind, UniverseOrigin};

/// Classification of a radar contact on the cockpit holographic scanner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadarContactKind {
    /// Hostile Kharos Raider interceptor.
    Enemy,
    /// Landable rocky planet.
    RockyPlanet,
    /// Colossal gas giant.
    GasGiant,
    /// System central star.
    Star,
}

/// Ship-local contact projected onto the bottom elliptical radar.
#[derive(Debug, Clone, Copy)]
pub struct RadarContact {
    /// Normalized right offset `[-1, 1]`.
    pub rel_x: f32,
    /// Normalized vertical offset `[-1, 1]` (`+` = above ship plane).
    pub rel_y: f32,
    /// Normalized forward offset `[-1, 1]` (`+` = ahead of nose).
    pub rel_z: f32,
    /// Contact archetype.
    pub kind: RadarContactKind,
}

/// Celestial marker projected into viewport pixel space.
#[derive(Debug, Clone)]
pub struct ProjectedCelestial {
    /// Body index inside [`UniverseOrigin::bodies`].
    pub body_id: usize,
    /// Display name.
    pub name: String,
    /// Concise classification tag.
    pub kind_tag: &'static str,
    /// Distance from player ship (`m`, full `f64` precision across 30+ AU).
    pub dist_m: f64,
    /// Viewport coordinates `[x, y]`.
    pub screen: [f32; 2],
    /// Whether this body is the active Pulse Drive target.
    pub is_selected: bool,
    /// `true` if this body is the system star.
    pub is_star: bool,
}

/// Off-screen Raider directional chevron plotted along the viewport rim.
#[derive(Debug, Clone, Copy)]
pub struct OffscreenChevron {
    /// Normalized screen-space direction `(x right, y down)`.
    pub dir: [f32; 2],
    /// Distance to Raider (`m`).
    pub dist_m: f32,
}

/// Staggers 2D Star Map labels vertically whenever icons cluster closely together.
#[must_use]
pub fn stagger_map_labels(coords: &[(usize, f32, f32, f32)]) -> Vec<(usize, f32, f32)> {
    let mut placed: Vec<(usize, f32, f32)> = Vec::with_capacity(coords.len());
    for &(id, px, py, radius) in coords {
        let mut label_y = py + radius + 8.0;
        for step in 0..4_i16 {
            let candidate = if step == 0 {
                label_y
            } else if step % 2 == 1 {
                py - radius - 14.0 - f32::from(step - 1) * 8.0
            } else {
                py + radius + 8.0 + f32::from(step) * 8.0
            };
            let collides = placed
                .iter()
                .any(|&(_, ox, oy)| (ox - px).abs() < 86.0 && (oy - candidate).abs() < 16.0);
            if !collides {
                label_y = candidate;
                break;
            }
        }
        placed.push((id, px, label_y));
    }
    placed
}

fn teal_color() -> egui::Color32 {
    let [r, g, b] = ACCENT_PRIMARY.to_f32_array();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0..255 sRGB channel"
    )]
    egui::Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

fn sky_cyan_color() -> egui::Color32 {
    let [r, g, b] = ACCENT_HOVER.to_f32_array();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0..255 sRGB channel"
    )]
    egui::Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

fn format_distance_m(dist_m: f64) -> String {
    if dist_m >= 0.05 * AU_METERS {
        format!("{:.2} AU", dist_m / AU_METERS)
    } else if dist_m >= 1_000_000.0 {
        format!("{:.1} Mm", dist_m / 1_000_000.0)
    } else if dist_m >= 10_000.0 {
        format!("{:.1} km", dist_m / 1_000.0)
    } else if dist_m >= 1_000.0 {
        format!("{:.2} km", dist_m / 1_000.0)
    } else {
        format!("{dist_m:.0} m")
    }
}

/// Draws a curved circular gauge arc with `segments` tessellated stroke segments.
fn paint_arc(
    painter: &egui::Painter,
    center: egui::Pos2,
    radius: f32,
    start_angle: f32,
    end_angle: f32,
    stroke: egui::Stroke,
    segments: usize,
) {
    let pts: Vec<egui::Pos2> = (0..=segments)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "Small segment count")]
            let t = (i as f32) / (segments.max(1) as f32);
            let a = start_angle + (end_angle - start_angle) * t;
            egui::pos2(center.x + radius * a.cos(), center.y + radius * a.sin())
        })
        .collect();
    painter.add(egui::Shape::line(pts, stroke));
}

fn hud_card_frame(fill: egui::Color32, margin: egui::Margin) -> egui::Frame {
    egui::Frame::new()
        .fill(fill)
        .stroke(HAIRLINE_STROKE)
        .corner_radius(CORNER_CARD)
        .inner_margin(margin)
}

fn paint_ellipse(
    painter: &egui::Painter,
    center: egui::Pos2,
    rad_x: f32,
    rad_y: f32,
    fill: Option<egui::Color32>,
    stroke: egui::Stroke,
) {
    let segs = 40_usize;
    let pts: Vec<egui::Pos2> = (0..segs)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "40 segments")]
            let angle = ((i as f32) / (segs as f32)) * std::f32::consts::TAU;
            egui::pos2(
                center.x + rad_x * angle.cos(),
                center.y + rad_y * angle.sin(),
            )
        })
        .collect();
    if let Some(fill_col) = fill {
        painter.add(egui::Shape::convex_polygon(
            pts.clone(),
            fill_col,
            egui::Stroke::NONE,
        ));
    }
    if stroke != egui::Stroke::NONE {
        painter.add(egui::Shape::closed_line(pts, stroke));
    }
}

/// Renders the full aerospace visor HUD, world-space celestial markers, elliptical radar,
/// optional `H` controls panel, and interactive `Tab` Star Map + Hyperdrive console.
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Unified cockpit HUD painter, elliptical scanner, and interactive Star Map modal"
)]
pub fn render_voidbreaker_hud(
    ctx: &egui::Context,
    arena: &mut VoidbreakerArenaState,
    sector: &VoidbreakerSectorState,
    universe: &mut UniverseOrigin,
) {
    let screen = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("voidbreaker_visor_painter"),
    ));
    let center = screen.center();
    let teal = teal_color();
    let cyan = sky_cyan_color();
    let hud_muted = egui::Color32::from_rgba_unmultiplied(180, 210, 224, 150);

    // 1. Pulse-Drive subtle radial speed lines around peripheral screen edges
    if arena.pulse_active || arena.hyperjump_timer > 0.0 {
        let streak_alpha = if arena.hyperjump_timer > 0.0 { 165 } else { 85 };
        let streak_col = egui::Color32::from_rgba_unmultiplied(125, 226, 255, streak_alpha);
        for i in 0..20_u32 {
            #[expect(clippy::cast_precision_loss, reason = "Loop index < 20")]
            let base_ang = (i as f32) * (std::f32::consts::TAU / 20.0);
            let phase = (arena.elapsed_secs * 6.5 + (i as f32) * 0.37).fract();
            let r0 = screen.height() * (0.28 + phase * 0.36);
            let r1 = r0 + screen.height() * 0.14;
            let p0 = egui::pos2(
                center.x + base_ang.cos() * r0,
                center.y + base_ang.sin() * r0,
            );
            let p1 = egui::pos2(
                center.x + base_ang.cos() * r1,
                center.y + base_ang.sin() * r1,
            );
            painter.line_segment([p0, p1], egui::Stroke::new(1.5, streak_col));
        }
    }

    // Only draw world reticle & markers when Star Map modal isn't covering center view
    if !arena.star_map_open {
        // 2. Projected Celestial Diamond Markers (look-angle opacity fade + de-overlap)
        let mut drawn_labels: Vec<egui::Pos2> =
            Vec::with_capacity(arena.projected_celestials.len());
        let max_radial = (screen.width().hypot(screen.height()) * 0.42).max(1.0);
        for cel in &arena.projected_celestials {
            let p = egui::pos2(cel.screen[0], cel.screen[1]);
            if !screen.shrink(28.0).contains(p) {
                continue;
            }
            let edge_ratio = (p.distance(center) / max_radial).clamp(0.0, 1.0);
            let look_fade = if cel.is_selected {
                1.0
            } else {
                (1.0 - edge_ratio * 0.72).clamp(0.18, 0.92)
            };
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "0..255 sRGB alpha"
            )]
            let alpha_u8 = (255.0 * look_fade) as u8;

            let marker_col = if cel.is_selected {
                cyan
            } else if cel.is_star {
                egui::Color32::from_rgba_unmultiplied(255, 212, 128, alpha_u8)
            } else {
                egui::Color32::from_rgba_unmultiplied(195, 215, 230, (alpha_u8 / 4) * 3)
            };
            let d = if cel.is_selected { 9.0 } else { 6.0 };
            painter.line_segment(
                [egui::pos2(p.x, p.y - d), egui::pos2(p.x + d, p.y)],
                egui::Stroke::new(1.4, marker_col),
            );
            painter.line_segment(
                [egui::pos2(p.x + d, p.y), egui::pos2(p.x, p.y + d)],
                egui::Stroke::new(1.4, marker_col),
            );
            painter.line_segment(
                [egui::pos2(p.x, p.y + d), egui::pos2(p.x - d, p.y)],
                egui::Stroke::new(1.4, marker_col),
            );
            painter.line_segment(
                [egui::pos2(p.x - d, p.y), egui::pos2(p.x, p.y - d)],
                egui::Stroke::new(1.4, marker_col),
            );

            if cel.is_selected {
                let b = 15.0;
                let s = 5.0;
                for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let corner = egui::pos2(p.x + dx * b, p.y + dy * b);
                    painter.line_segment(
                        [corner, egui::pos2(corner.x - dx * s, corner.y)],
                        egui::Stroke::new(1.8, cyan),
                    );
                    painter.line_segment(
                        [corner, egui::pos2(corner.x, corner.y - dy * s)],
                        egui::Stroke::new(1.8, cyan),
                    );
                }
            }

            let overlaps_prior = drawn_labels
                .iter()
                .any(|prior| (prior.x - p.x).abs() < 120.0 && (prior.y - p.y).abs() < 26.0);
            if cel.is_selected || (!overlaps_prior && look_fade >= 0.34) {
                drawn_labels.push(p);
                let label = format!(
                    "{}  {}",
                    cel.name.to_uppercase(),
                    format_distance_m(cel.dist_m)
                );
                painter.text(
                    egui::pos2(p.x + 14.0, p.y - 7.0),
                    egui::Align2::LEFT_CENTER,
                    label,
                    egui::FontId::monospace(if cel.is_selected { 11.5 } else { 10.5 }),
                    marker_col,
                );
                if cel.is_selected {
                    painter.text(
                        egui::pos2(p.x + 14.0, p.y + 8.0),
                        egui::Align2::LEFT_CENTER,
                        cel.kind_tag,
                        egui::FontId::proportional(10.0),
                        hud_muted,
                    );
                }
            }
        }

        // 3. Prograde Velocity Vector Indicator
        if let Some([px, py]) = arena.prograde_screen {
            let pp = egui::pos2(px, py);
            if screen.shrink(40.0).contains(pp) {
                let col = egui::Color32::from_rgba_unmultiplied(110, 232, 198, 170);
                painter.circle_stroke(pp, 5.5, egui::Stroke::new(1.3, col));
                painter.line_segment(
                    [egui::pos2(pp.x - 10.0, pp.y), egui::pos2(pp.x - 5.5, pp.y)],
                    egui::Stroke::new(1.2, col),
                );
                painter.line_segment(
                    [egui::pos2(pp.x + 5.5, pp.y), egui::pos2(pp.x + 10.0, pp.y)],
                    egui::Stroke::new(1.2, col),
                );
                painter.line_segment(
                    [egui::pos2(pp.x, pp.y - 10.0), egui::pos2(pp.x, pp.y - 5.5)],
                    egui::Stroke::new(1.2, col),
                );
            }
        }

        // 4. Center Aerospace Crosshair + Mouse Flight Stick Tether
        let reticle_gap = 12.0_f32;
        let reticle_arm = 24.0_f32;
        let reticle_col = egui::Color32::from_rgba_unmultiplied(212, 238, 248, 195);
        painter.circle_stroke(center, 2.0, egui::Stroke::new(1.3, teal));
        painter.line_segment(
            [
                egui::pos2(center.x - reticle_arm, center.y),
                egui::pos2(center.x - reticle_gap, center.y),
            ],
            egui::Stroke::new(1.4, reticle_col),
        );
        painter.line_segment(
            [
                egui::pos2(center.x + reticle_gap, center.y),
                egui::pos2(center.x + reticle_arm, center.y),
            ],
            egui::Stroke::new(1.4, reticle_col),
        );
        painter.line_segment(
            [
                egui::pos2(center.x, center.y - reticle_arm * 0.75),
                egui::pos2(center.x, center.y - reticle_gap),
            ],
            egui::Stroke::new(1.4, reticle_col),
        );
        painter.line_segment(
            [
                egui::pos2(center.x, center.y + reticle_gap),
                egui::pos2(center.x, center.y + reticle_arm * 0.75),
            ],
            egui::Stroke::new(1.4, reticle_col),
        );

        if arena.mouse_steer_enabled {
            let steer_pos = egui::pos2(
                center.x + arena.cursor_aim_offset[0] * (screen.width() * 0.14),
                center.y + arena.cursor_aim_offset[1] * (screen.height() * 0.14),
            );
            if steer_pos.distance(center) > 7.0 {
                painter.line_segment(
                    [center, steer_pos],
                    egui::Stroke::new(
                        1.0,
                        egui::Color32::from_rgba_unmultiplied(125, 226, 255, 110),
                    ),
                );
                painter.circle_stroke(steer_pos, 4.0, egui::Stroke::new(1.3, cyan));
            }
        }

        // Hit marker flash
        if arena.hit_marker_timer > 0.0 {
            let hit_col = egui::Color32::from_rgb(255, 194, 92);
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                painter.line_segment(
                    [
                        egui::pos2(center.x + dx * 8.0, center.y + dy * 8.0),
                        egui::pos2(center.x + dx * 18.0, center.y + dy * 18.0),
                    ],
                    egui::Stroke::new(2.2, hit_col),
                );
            }
        }

        // 5. Left & Right Visor Curved Gauge Arcs (Speed / Pulse vs Shield / Hull)
        let arc_r = (screen.height() * 0.24).clamp(135.0, 210.0);
        let bg_arc = egui::Stroke::new(3.5, egui::Color32::from_rgba_unmultiplied(28, 42, 54, 130));

        // Left Arc: Speed ratio (pi - 0.55 to pi + 0.55)
        let l_start = std::f32::consts::PI + 0.52;
        let l_end = std::f32::consts::PI - 0.52;
        paint_arc(&painter, center, arc_r, l_start, l_end, bg_arc, 24);
        let speed_frac = match arena.speed_tier {
            SpeedTier::FoldJump => 1.0,
            SpeedTier::Supercruise => {
                (0.25 + (arena.supercruise_speed_c as f32 / 400.0) * 0.75).clamp(0.25, 1.0)
            }
            SpeedTier::OrbitalAtmo => (arena.f64_speed_mps as f32 / 15_000.0).clamp(0.15, 1.0),
            SpeedTier::Combat => (arena.speed_mps / 1_500.0).clamp(0.0, 1.0),
        };
        let speed_col = match arena.speed_tier {
            SpeedTier::Supercruise | SpeedTier::FoldJump => cyan,
            SpeedTier::OrbitalAtmo => COLOR_STATUS_WARN,
            SpeedTier::Combat => teal,
        };
        paint_arc(
            &painter,
            center,
            arc_r,
            l_start,
            l_start + (l_end - l_start) * speed_frac,
            egui::Stroke::new(4.0, speed_col),
            24,
        );

        // Inner left boost arc
        let boost_r = arc_r - 10.0;
        let boost_frac = (arena.boost_energy / 100.0).clamp(0.0, 1.0);
        paint_arc(
            &painter,
            center,
            boost_r,
            l_start + 0.08,
            l_end - 0.08,
            bg_arc,
            18,
        );
        paint_arc(
            &painter,
            center,
            boost_r,
            l_start + 0.08,
            l_start + 0.08 + ((l_end - 0.08) - (l_start + 0.08)) * boost_frac,
            egui::Stroke::new(2.5, egui::Color32::from_rgb(122, 224, 255)),
            18,
        );

        let speed_text =
            if arena.speed_tier == SpeedTier::Supercruise || arena.supercruise_speed_c >= 0.05 {
                format!("{:.2} c", arena.supercruise_speed_c)
            } else if arena.f64_speed_mps >= 1_000.0 {
                format!("{:.2} km/s", arena.f64_speed_mps / 1_000.0)
            } else {
                format!("{:.0} m/s", arena.speed_mps)
            };
        painter.text(
            egui::pos2(center.x - arc_r - 16.0, center.y - 8.0),
            egui::Align2::RIGHT_CENTER,
            speed_text,
            egui::FontId::monospace(15.0),
            egui::Color32::WHITE,
        );
        let tier_sub = if arena.in_atmosphere && arena.dynamic_pressure_pa > 50.0 {
            format!(
                "{} · Q {:.1} kPa",
                arena.speed_tier.label(),
                arena.dynamic_pressure_pa / 1_000.0
            )
        } else {
            format!(
                "{} · {}",
                arena.speed_tier.label(),
                if sector.flight_assist_enabled {
                    "ASSIST ON"
                } else {
                    "NEWTONIAN"
                }
            )
        };
        painter.text(
            egui::pos2(center.x - arc_r - 16.0, center.y + 11.0),
            egui::Align2::RIGHT_CENTER,
            tier_sub,
            egui::FontId::monospace(10.0),
            speed_col,
        );

        // Right Arc: Shield & Hull (-0.52 to +0.52)
        let r_start = 0.52_f32;
        let r_end = -0.52_f32;
        paint_arc(&painter, center, arc_r, r_start, r_end, bg_arc, 24);
        let shield_frac = (arena.shield / 100.0).clamp(0.0, 1.0);
        paint_arc(
            &painter,
            center,
            arc_r,
            r_start,
            r_start + (r_end - r_start) * shield_frac,
            egui::Stroke::new(4.0, COLOR_STATUS_OK),
            24,
        );

        let hull_r = arc_r - 10.0;
        let hull_frac = (arena.hull / 100.0).clamp(0.0, 1.0);
        let hull_col = if hull_frac > 0.45 {
            egui::Color32::from_rgb(230, 238, 244)
        } else {
            COLOR_STATUS_ERR
        };
        paint_arc(
            &painter,
            center,
            hull_r,
            r_start - 0.08,
            r_end + 0.08,
            bg_arc,
            18,
        );
        paint_arc(
            &painter,
            center,
            hull_r,
            r_start - 0.08,
            r_start - 0.08 + ((r_end + 0.08) - (r_start - 0.08)) * hull_frac,
            egui::Stroke::new(2.5, hull_col),
            18,
        );

        painter.text(
            egui::pos2(center.x + arc_r + 16.0, center.y - 8.0),
            egui::Align2::LEFT_CENTER,
            format!("SHD {:>3.0}%", arena.shield),
            egui::FontId::monospace(13.5),
            COLOR_STATUS_OK,
        );
        painter.text(
            egui::pos2(center.x + arc_r + 16.0, center.y + 10.0),
            egui::Align2::LEFT_CENTER,
            format!("HULL {:>3.0}% · {} PTS", arena.hull, arena.score),
            egui::FontId::monospace(10.5),
            hud_muted,
        );

        // 6. Enemy Raider Lead & Diamond Box
        if let Some([tx, ty]) = arena.nearest_target_screen
            && let Some(dist) = arena.nearest_target_dist
        {
            let target_pos = egui::pos2(tx, ty);
            if screen.shrink(30.0).contains(target_pos) {
                let err = COLOR_STATUS_ERR;
                painter.rect_stroke(
                    egui::Rect::from_center_size(target_pos, egui::vec2(26.0, 26.0)),
                    2.0,
                    egui::Stroke::new(1.6, err),
                    egui::StrokeKind::Outside,
                );
                painter.text(
                    egui::pos2(tx, ty + 20.0),
                    egui::Align2::CENTER_TOP,
                    format!("RAIDER  {dist:.0}m"),
                    egui::FontId::monospace(10.5),
                    err,
                );
            }
        }
        if let Some([lx, ly]) = arena.nearest_target_lead_screen {
            let lead_pos = egui::pos2(lx, ly);
            if screen.shrink(30.0).contains(lead_pos) {
                let lead_col = if arena.gimbal_lock_strength > 0.25 {
                    cyan
                } else {
                    COLOR_STATUS_WARN
                };
                painter.circle_stroke(lead_pos, 8.0, egui::Stroke::new(1.4, lead_col));
                if arena.gimbal_lock_strength > 0.25 {
                    painter.line_segment(
                        [center, lead_pos],
                        egui::Stroke::new(
                            1.0,
                            egui::Color32::from_rgba_unmultiplied(125, 226, 255, 85),
                        ),
                    );
                }
            }
        }

        // 6b. Off-screen Raider Directional Chevrons (viewport rim)
        let rim_x = (screen.width() * 0.5 - 42.0).max(80.0);
        let rim_y = (screen.height() * 0.5 - 42.0).max(80.0);
        for chev in &arena.offscreen_raiders {
            let dir_x = chev.dir[0];
            let dir_y = chev.dir[1];
            let scale_x = if dir_x.abs() > 1e-4 {
                rim_x / dir_x.abs()
            } else {
                f32::MAX
            };
            let scale_y = if dir_y.abs() > 1e-4 {
                rim_y / dir_y.abs()
            } else {
                f32::MAX
            };
            let scale = scale_x.min(scale_y);
            let pos = egui::pos2(center.x + dir_x * scale, center.y + dir_y * scale);
            let perp = egui::vec2(-dir_y, dir_x);
            let fwd = egui::vec2(dir_x, dir_y);
            let tip = pos + fwd * 8.0;
            let left = pos - fwd * 5.0 - perp * 6.0;
            let right = pos - fwd * 5.0 + perp * 6.0;
            painter.add(egui::Shape::convex_polygon(
                vec![tip, left, right],
                COLOR_STATUS_ERR,
                egui::Stroke::NONE,
            ));
            let text_pos = pos - fwd * 14.0;
            painter.text(
                text_pos,
                egui::Align2::CENTER_CENTER,
                format_distance_m(f64::from(chev.dist_m)),
                egui::FontId::monospace(9.5),
                COLOR_STATUS_ERR,
            );
        }

        // 6c. Top Aerospace Heading Compass Strip (0-360° + Target & Raider Pips)
        let compass_w = (screen.width() * 0.34).clamp(280.0, 420.0);
        let compass_y = 46.0_f32;
        let compass_left = center.x - compass_w * 0.5;
        let compass_rect = egui::Rect::from_min_max(
            egui::pos2(compass_left, compass_y - 12.0),
            egui::pos2(compass_left + compass_w, compass_y + 14.0),
        );
        painter.rect_filled(
            compass_rect,
            4.0,
            egui::Color32::from_rgba_unmultiplied(10, 16, 24, 155),
        );
        let px_per_deg = compass_w / 100.0;
        let heading_deg = arena.ship_yaw_deg;
        let first_tick = ((heading_deg - 50.0) / 15.0).floor() as i32 * 15;
        for step in 0..8_i32 {
            let tick_deg = first_tick + step * 15;
            let rel_deg = (tick_deg as f32) - heading_deg;
            let tx = center.x + rel_deg * px_per_deg;
            if tx < compass_left + 8.0 || tx > compass_left + compass_w - 8.0 {
                continue;
            }
            let norm_deg = tick_deg.rem_euclid(360);
            let major = norm_deg % 45 == 0;
            painter.line_segment(
                [
                    egui::pos2(tx, compass_y - if major { 6.0 } else { 3.0 }),
                    egui::pos2(tx, compass_y + 2.0),
                ],
                egui::Stroke::new(
                    1.1,
                    egui::Color32::from_rgba_unmultiplied(
                        180,
                        215,
                        232,
                        if major { 185 } else { 95 },
                    ),
                ),
            );
            if major {
                let lbl = match norm_deg {
                    0 => "N".to_owned(),
                    45 => "NE".to_owned(),
                    90 => "E".to_owned(),
                    135 => "SE".to_owned(),
                    180 => "S".to_owned(),
                    225 => "SW".to_owned(),
                    270 => "W".to_owned(),
                    315 => "NW".to_owned(),
                    _ => format!("{norm_deg:03}"),
                };
                painter.text(
                    egui::pos2(tx, compass_y + 8.0),
                    egui::Align2::CENTER_CENTER,
                    lbl,
                    egui::FontId::monospace(9.5),
                    hud_muted,
                );
            }
        }
        // Center lubber notch
        painter.line_segment(
            [
                egui::pos2(center.x, compass_y - 11.0),
                egui::pos2(center.x, compass_y - 5.0),
            ],
            egui::Stroke::new(1.8, cyan),
        );
        // Selected body & Raider compass pips
        for (bearing_opt, pip_col) in [
            (arena.target_bearing_deg, cyan),
            (arena.nearest_raider_bearing_deg, COLOR_STATUS_ERR),
        ] {
            if let Some(bearing) = bearing_opt {
                let diff = (bearing - heading_deg + 540.0).rem_euclid(360.0) - 180.0;
                let px = (center.x + diff * px_per_deg)
                    .clamp(compass_left + 6.0, compass_left + compass_w - 6.0);
                painter.circle_filled(egui::pos2(px, compass_y - 8.0), 3.2, pip_col);
            }
        }

        // 7. Bottom Elliptical 3D Tactical Scanner
        let radar_center = egui::pos2(center.x, screen.bottom() - 84.0);
        let rx = 98.0_f32;
        let ry = 38.0_f32;
        paint_ellipse(
            &painter,
            radar_center,
            rx,
            ry,
            Some(egui::Color32::from_rgba_unmultiplied(9, 15, 22, 165)),
            egui::Stroke::new(
                1.3,
                egui::Color32::from_rgba_unmultiplied(110, 210, 232, 130),
            ),
        );
        paint_ellipse(
            &painter,
            radar_center,
            rx * 0.52,
            ry * 0.52,
            None,
            egui::Stroke::new(
                0.8,
                egui::Color32::from_rgba_unmultiplied(110, 210, 232, 55),
            ),
        );
        // Forward FOV wedge
        painter.line_segment(
            [
                radar_center,
                egui::pos2(radar_center.x - 42.0, radar_center.y - ry * 0.92),
            ],
            egui::Stroke::new(
                0.9,
                egui::Color32::from_rgba_unmultiplied(125, 226, 255, 70),
            ),
        );
        painter.line_segment(
            [
                radar_center,
                egui::pos2(radar_center.x + 42.0, radar_center.y - ry * 0.92),
            ],
            egui::Stroke::new(
                0.9,
                egui::Color32::from_rgba_unmultiplied(125, 226, 255, 70),
            ),
        );
        // Ship center blip
        painter.circle_filled(radar_center, 2.5, egui::Color32::WHITE);

        for contact in &arena.radar_contacts {
            let bx = radar_center.x + contact.rel_x * (rx - 10.0);
            let by = radar_center.y - contact.rel_z * (ry - 6.0);
            let stalk_top = egui::pos2(bx, by - contact.rel_y * 18.0);
            let base_pt = egui::pos2(bx, by);
            let (col, r) = match contact.kind {
                RadarContactKind::Enemy => (COLOR_STATUS_ERR, 3.0),
                RadarContactKind::RockyPlanet => (teal, 3.8),
                RadarContactKind::GasGiant => (COLOR_STATUS_WARN, 4.2),
                RadarContactKind::Star => (egui::Color32::from_rgb(255, 218, 128), 4.5),
            };
            painter.line_segment(
                [base_pt, stalk_top],
                egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 120),
                ),
            );
            painter.circle_filled(stalk_top, r, col);
        }
    }

    // 8. Top Telemetry Header Pill (Compact System / Zone / True Planet Surface AGL)
    egui::Area::new(egui::Id::new("voidbreaker_top_telemetry"))
        .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 8.0))
        .interactable(false)
        .show(ctx, |ui| {
            hud_card_frame(
                egui::Color32::from_rgba_unmultiplied(10, 16, 24, 185),
                egui::Margin::symmetric(14, 5),
            )
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        mono_metric(universe.system_name.to_uppercase())
                            .size(11.5)
                            .color(COLOR_ACCENT_HOVER),
                    );
                    ui.label(muted(" // "));
                    let zone_col = if arena.in_atmosphere {
                        COLOR_STATUS_WARN
                    } else {
                        COLOR_ACCENT_PRIMARY
                    };
                    ui.label(
                        mono_metric(format!(
                            "{} · {}",
                            arena.nearest_body_name.to_uppercase(),
                            if arena.in_atmosphere {
                                "ATMOSPHERE"
                            } else {
                                arena.nearest_body_kind.as_str()
                            }
                        ))
                        .size(11.0)
                        .color(zone_col),
                    );
                    ui.label(muted(" // "));
                    let alt_text = arena.nearest_planet_agl_m.map_or_else(
                        || format!("{} · DEEP SPACE", arena.speed_tier.label()),
                        |agl| {
                            format!(
                                "{} · AGL {}",
                                arena.speed_tier.label(),
                                format_distance_m(f64::from(agl))
                            )
                        },
                    );
                    ui.label(mono_metric(alt_text).size(11.0).color(COLOR_TEXT_PRIMARY));
                });
            });
        });

    // 9. Bottom Controls Bar Hint
    egui::Area::new(egui::Id::new("voidbreaker_bottom_hint"))
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -10.0))
        .interactable(false)
        .show(ctx, |ui| {
            ui.label(
                muted("TAB Star Map · X Orbital Tier · B Supercruise (0.1c-400c) · J Fold Jump · N Target · V Cam · H Controls")
                    .size(11.0),
            );
        });

    // 10. Toast Notification
    if let Some(toast) = &arena.toast_text
        && arena.toast_timer > 0.0
    {
        egui::Area::new(egui::Id::new("voidbreaker_toast"))
            .anchor(egui::Align2::CENTER_TOP, egui::vec2(0.0, 58.0))
            .interactable(false)
            .show(ctx, |ui| {
                hud_card_frame(
                    egui::Color32::from_rgba_unmultiplied(12, 20, 30, 210),
                    egui::Margin::symmetric(14, 6),
                )
                .show(ui, |ui| {
                    ui.label(
                        mono_metric(toast.as_str())
                            .size(11.5)
                            .color(COLOR_ACCENT_HOVER),
                    );
                });
            });
    }

    // 11. H Controls Overlay
    if arena.help_open && !arena.star_map_open {
        egui::Area::new(egui::Id::new("voidbreaker_help_card"))
            .anchor(egui::Align2::LEFT_TOP, egui::vec2(18.0, 64.0))
            .show(ctx, |ui| {
                hud_card_frame(
                    egui::Color32::from_rgba_unmultiplied(12, 18, 28, 228),
                    egui::Margin::same(14),
                )
                .show(ui, |ui| {
                    ui.label(
                        heading("FLIGHT CONTROLS")
                            .size(13.5)
                            .color(COLOR_ACCENT_HOVER),
                    );
                    ui.add_space(6.0);
                    for (k, d) in [
                        ("WASD / R / C", "6-DoF Thrusters"),
                        ("Mouse / Arrows / Q E", "Pitch, Yaw & Roll"),
                        ("Shift", "Afterburner Boost (Tier 1 Combat)"),
                        ("X", "Toggle Tier 2 Orbital/Atmo (1.5-15 km/s)"),
                        ("B", "Toggle Tier 3 Supercruise (0.1c-400c)"),
                        ("J", "Tier 4 Fold Jump to Next System"),
                        ("N", "Cycle Celestial Navigation Target"),
                        ("Space / Left Click", "Twin Plasma Cannons"),
                        ("V / F / M", "Cockpit Cam / Flight Assist / Mouse Steer"),
                        ("Tab / H / Esc", "Star Map / Controls / Menu"),
                    ] {
                        ui.horizontal(|ui| {
                            ui.label(
                                mono_metric(format!("{k:<22}"))
                                    .size(11.0)
                                    .color(COLOR_ACCENT_PRIMARY),
                            );
                            ui.label(muted(d).size(11.0));
                        });
                    }
                });
            });
    }

    // 12. Interactive TAB Star Map & Galaxy Hyperdrive Plotter
    if arena.star_map_open {
        render_star_map_modal(ctx, arena, universe);
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Interactive Star Map modal renders system orbits, selectable planets, Pulse Engage button, and Hyperdrive destinations"
)]
fn render_star_map_modal(
    ctx: &egui::Context,
    arena: &mut VoidbreakerArenaState,
    universe: &mut UniverseOrigin,
) {
    let player_world = universe.render_to_world(arena.ship_pos);

    egui::Window::new("star_map_window")
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .fixed_size(egui::vec2(860.0, 520.0))
        .frame(hud_card_frame(
            egui::Color32::from_rgba_unmultiplied(10, 15, 22, 242),
            egui::Margin::same(18),
        ))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(
                        heading(format!("GALACTIC NAVIGATION // {}", universe.system_name.to_uppercase()))
                            .size(16.0)
                            .color(COLOR_TEXT_PRIMARY),
                    );
                    ui.label(
                        muted("Select a planet, star, or gas giant to lock Pulse Drive, or Hyperjump to an adjacent star system.")
                            .size(11.5),
                    );
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Close (TAB)").clicked() {
                        arena.star_map_open = false;
                    }
                });
            });
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(10.0);

            ui.columns(2, |cols| {
                // Left column: Top-down interactive orbital schematic
                let (rect, _) = cols[0].allocate_exact_size(egui::vec2(400.0, 410.0), egui::Sense::hover());
                let p = cols[0].painter_at(rect);
                p.rect_filled(rect, 6.0, egui::Color32::from_rgb(7, 11, 18));
                p.rect_stroke(
                    rect,
                    6.0,
                    egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(110, 195, 220, 45)),
                    egui::StrokeKind::Inside,
                );

                // Logarithmic AU radial projection centered on system star so 1..30 AU orbits stay readable
                let max_au = universe
                    .bodies
                    .iter()
                    .map(|b| b.world_pos.length() / AU_METERS)
                    .fold(2.0_f64, f64::max)
                    + 1.0;
                let map_center = rect.center();
                let max_map_r = f64::from(rect.width().min(rect.height()) * 0.43);
                let log_denom = (1.0 + max_au * 1.4).ln().max(1e-4);
                let project_map_pos = |world: glam::DVec3| -> egui::Pos2 {
                    let dist_au = (world.length() / AU_METERS).max(0.0);
                    let r_frac = (1.0 + dist_au * 1.4).ln() / log_denom;
                    let r_px = (r_frac * max_map_r) as f32;
                    let ang = (world.z).atan2(world.x) as f32;
                    egui::pos2(map_center.x + ang.cos() * r_px, map_center.y + ang.sin() * r_px)
                };

                // Subtle AU orbital guide rings
                for au_ring in [1.0_f64, 5.0, 15.0, 30.0] {
                    if au_ring <= max_au {
                        let r_px = (((1.0 + au_ring * 1.4).ln() / log_denom) * max_map_r) as f32;
                        p.circle_stroke(
                            map_center,
                            r_px,
                            egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(90, 140, 175, 32)),
                        );
                    }
                }

                // Plot every star / planet / gas giant with staggered labels
                let mut raw_coords = Vec::with_capacity(universe.bodies.len());
                for body in &universe.bodies {
                    let pos = project_map_pos(body.world_pos);
                    let r = match &body.kind {
                        CelestialKind::Star { .. } => 11.0,
                        CelestialKind::RockyPlanet { .. } => 6.5,
                        CelestialKind::GasGiant { .. } => 9.0,
                    };
                    raw_coords.push((body.id, pos.x, pos.y, r));
                }
                let staggered = stagger_map_labels(&raw_coords);

                for body in &universe.bodies {
                    let pos = project_map_pos(body.world_pos);
                    let is_sel = universe.selected_body_id == Some(body.id);

                    let (col, r) = match &body.kind {
                        CelestialKind::Star { .. } => (egui::Color32::from_rgb(255, 206, 118), 11.0),
                        CelestialKind::RockyPlanet { .. } => (teal_color(), 6.5),
                        CelestialKind::GasGiant { .. } => (COLOR_STATUS_WARN, 9.0),
                    };
                    p.circle_filled(pos, r, col);
                    if matches!(body.kind, CelestialKind::GasGiant { has_rings: true, .. }) {
                        paint_ellipse(
                            &p,
                            pos,
                            14.5,
                            5.2,
                            None,
                            egui::Stroke::new(1.3, egui::Color32::from_rgba_unmultiplied(240, 210, 165, 190)),
                        );
                    }
                    if is_sel {
                        p.circle_stroke(pos, r + 5.0, egui::Stroke::new(1.6, COLOR_ACCENT_HOVER));
                    }
                    let label_y = staggered
                        .iter()
                        .find(|&&(id, _, _)| id == body.id)
                        .map_or(pos.y + r + 8.0, |&(_, _, ly)| ly);
                    if (label_y - (pos.y + r + 8.0)).abs() > 2.0 {
                        p.line_segment(
                            [pos, egui::pos2(pos.x, label_y)],
                            egui::Stroke::new(0.8, egui::Color32::from_rgba_unmultiplied(150, 180, 205, 95)),
                        );
                    }
                    p.text(
                        egui::pos2(pos.x, label_y),
                        egui::Align2::CENTER_TOP,
                        body.name.as_str(),
                        egui::FontId::monospace(10.0),
                        if is_sel { COLOR_ACCENT_HOVER } else { COLOR_TEXT_MUTED },
                    );
                }

                // Plot player chevron
                let ship_pt = project_map_pos(player_world);
                let ship_map = egui::pos2(
                    ship_pt.x.clamp(rect.left() + 8.0, rect.right() - 8.0),
                    ship_pt.y.clamp(rect.top() + 8.0, rect.bottom() - 8.0),
                );
                p.circle_filled(ship_map, 4.0, egui::Color32::WHITE);
                p.text(
                    egui::pos2(ship_map.x + 8.0, ship_map.y - 6.0),
                    egui::Align2::LEFT_CENTER,
                    "YOU",
                    egui::FontId::monospace(9.5),
                    egui::Color32::WHITE,
                );

                // Right column: Selectable Destination List + Hyperdrive Systems
                let ui = &mut cols[1];
                egui::ScrollArea::vertical()
                    .max_height(410.0)
                    .show(ui, |ui| {
                        ui.label(mono_metric("LOCAL SYSTEM BODIES").size(11.5).color(COLOR_ACCENT_PRIMARY));
                        ui.add_space(4.0);
                        for body in &universe.bodies {
                            let is_sel = universe.selected_body_id == Some(body.id);
                            let dist_m = (body.world_pos - player_world).length();
                            let btn_fill = if is_sel {
                                egui::Color32::from_rgba_unmultiplied(36, 128, 152, 95)
                            } else {
                                COLOR_BG_ELEVATED
                            };
                            egui::Frame::NONE
                                .fill(btn_fill)
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::symmetric(10, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            ui.label(heading(&body.name).size(12.5).color(COLOR_TEXT_PRIMARY));
                                            ui.label(
                                                muted(format!(
                                                    "{} · {:.2} AU orbit · {}",
                                                    body.kind_label(),
                                                    body.semi_major_axis_au(),
                                                    format_distance_m(dist_m)
                                                ))
                                                .size(10.5),
                                            );
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui.button("Supercruise").clicked() {
                                                universe.selected_body_id = Some(body.id);
                                                arena.request_pulse_engage = true;
                                                arena.star_map_open = false;
                                            }
                                            if ui.button(if is_sel { "Locked" } else { "Lock" }).clicked() {
                                                universe.selected_body_id = Some(body.id);
                                            }
                                        });
                                    });
                                });
                            ui.add_space(4.0);
                        }

                        ui.add_space(10.0);
                        ui.label(mono_metric("CAMPAIGN ANCHORS & INFINITE FOLD ROUTES").size(11.5).color(COLOR_ACCENT_HOVER));
                        ui.add_space(4.0);
                        for sys in &universe.neighboring_systems {
                            egui::Frame::NONE
                                .fill(COLOR_BG_ELEVATED)
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::symmetric(10, 7))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.vertical(|ui| {
                                            let prefix = if sys.is_campaign_anchor { "[ANCHOR] " } else { "" };
                                            ui.label(heading(format!("{prefix}{}", sys.name)).size(12.5).color(COLOR_TEXT_PRIMARY));
                                            ui.label(
                                                muted(format!(
                                                    "{} · {:.1} ly · {} Worlds",
                                                    sys.spectral.label(),
                                                    sys.distance_ly,
                                                    sys.planet_count
                                                ))
                                                .size(10.5),
                                            );
                                        });
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui.button("Jump (Warp)").clicked() {
                                                arena.pending_jump_system = Some(sys.system_index);
                                                arena.star_map_open = false;
                                            }
                                        });
                                    });
                                });
                            ui.add_space(4.0);
                        }
                    });
            });
        });
}
