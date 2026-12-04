//! Aerospace-precision dark theme tokens mapped from `vane-branding::tokens` into `egui 0.36`.

use bevy_egui::egui::{self, Color32, CornerRadius, Stroke, Visuals};
use vane_branding::tokens::{
    ACCENT_HOVER, ACCENT_PRIMARY, BG_CANVAS, BG_ELEVATED, BG_SURFACE, BORDER_SUBTLE,
    RADIUS_CARD_PX, RADIUS_CONTROL_PX, RADIUS_STUDIO_DENSE_PX, Rgb8, STATUS_ERR, STATUS_OK,
    STATUS_WARN, TEXT_MUTED, TEXT_PRIMARY,
};

/// Converts an 8-bit [`Rgb8`] brand token into an opaque [`egui::Color32`].
pub const fn rgb(c: Rgb8) -> Color32 {
    Color32::from_rgb(c.r, c.g, c.b)
}

/// Converts an 8-bit [`Rgb8`] brand token with explicit alpha into [`egui::Color32`].
pub fn rgba(c: Rgb8, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r, c.g, c.b, alpha)
}

/// Primary obsidian viewport canvas (`#0B0F14`).
pub const COLOR_BG_CANVAS: Color32 = rgb(BG_CANVAS);
/// Sidebar rail, server rows, inspector panels, and modal cards (`#121821`).
pub const COLOR_BG_SURFACE: Color32 = rgb(BG_SURFACE);
/// Hovered list items, active tabs, dropdown popovers, inputs (`#1A2330`).
pub const COLOR_BG_ELEVATED: Color32 = rgb(BG_ELEVATED);
/// 1 px hairline panel dividers and resting button outlines (`#263244`).
pub const COLOR_BORDER_SUBTLE: Color32 = rgb(BORDER_SUBTLE);
/// Primary Teal 500 CTA, active nav indicator, selection rings (`#14B8A6`).
pub const COLOR_ACCENT_PRIMARY: Color32 = rgb(ACCENT_PRIMARY);
/// Hover Teal 400 CTA, focused input rings (`#2DD4BF`).
pub const COLOR_ACCENT_HOVER: Color32 = rgb(ACCENT_HOVER);
/// Healthy latency / OK status (`#22C55E`).
pub const COLOR_STATUS_OK: Color32 = rgb(STATUS_OK);
/// Warning latency / budget approaching ceiling (`#F59E0B`).
pub const COLOR_STATUS_WARN: Color32 = rgb(STATUS_WARN);
/// Error / disconnect / GPU TDR alert (`#EF4444`).
pub const COLOR_STATUS_ERR: Color32 = rgb(STATUS_ERR);
/// High-contrast primary copy (`#F1F5F9`).
pub const COLOR_TEXT_PRIMARY: Color32 = rgb(TEXT_PRIMARY);
/// Secondary metadata, timestamps, subtle hints (`#94A3B8`).
pub const COLOR_TEXT_MUTED: Color32 = rgb(TEXT_MUTED);

/// Control button/input corner radius (`6 px`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Brand corner radii are small positive integers"
)]
pub const CORNER_CONTROL: CornerRadius = CornerRadius::same(RADIUS_CONTROL_PX as u8);

/// Card/modal corner radius (`10 px`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Brand corner radii are small positive integers"
)]
pub const CORNER_CARD: CornerRadius = CornerRadius::same(RADIUS_CARD_PX as u8);

/// Dense Studio panel corner radius (`4 px`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Brand corner radii are small positive integers"
)]
pub const CORNER_STUDIO_DENSE: CornerRadius = CornerRadius::same(RADIUS_STUDIO_DENSE_PX as u8);

/// Standard 1 px subtle hairline divider stroke (`#263244`).
pub const HAIRLINE_STROKE: Stroke = Stroke {
    width: 1.0,
    color: COLOR_BORDER_SUBTLE,
};

/// Builds the canonical Project Vane dark [`egui::Visuals`].
pub fn vane_visuals() -> Visuals {
    let mut v = Visuals::dark();
    v.override_text_color = Some(COLOR_TEXT_PRIMARY);
    v.panel_fill = COLOR_BG_SURFACE;
    v.window_fill = COLOR_BG_SURFACE;
    v.window_stroke = HAIRLINE_STROKE;
    v.window_corner_radius = CORNER_CARD;
    v.menu_corner_radius = CORNER_CONTROL;
    v.extreme_bg_color = COLOR_BG_CANVAS;
    v.faint_bg_color = COLOR_BG_ELEVATED;
    v.selection.bg_fill = rgba(ACCENT_PRIMARY, 56);
    v.selection.stroke = Stroke::new(1.0, COLOR_ACCENT_PRIMARY);

    v.widgets.noninteractive.bg_fill = COLOR_BG_SURFACE;
    v.widgets.noninteractive.weak_bg_fill = COLOR_BG_SURFACE;
    v.widgets.noninteractive.bg_stroke = HAIRLINE_STROKE;
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, COLOR_TEXT_MUTED);
    v.widgets.noninteractive.corner_radius = CORNER_CONTROL;

    v.widgets.inactive.bg_fill = COLOR_BG_ELEVATED;
    v.widgets.inactive.weak_bg_fill = COLOR_BG_ELEVATED;
    v.widgets.inactive.bg_stroke = HAIRLINE_STROKE;
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, COLOR_TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CORNER_CONTROL;

    v.widgets.hovered.bg_fill = COLOR_BG_ELEVATED;
    v.widgets.hovered.weak_bg_fill = COLOR_BG_ELEVATED;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, COLOR_ACCENT_HOVER);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, COLOR_TEXT_PRIMARY);
    v.widgets.hovered.corner_radius = CORNER_CONTROL;

    v.widgets.active.bg_fill = COLOR_ACCENT_PRIMARY;
    v.widgets.active.weak_bg_fill = COLOR_ACCENT_PRIMARY;
    v.widgets.active.bg_stroke = Stroke::new(1.0, COLOR_ACCENT_HOVER);
    v.widgets.active.fg_stroke = Stroke::new(1.0, COLOR_BG_CANVAS);
    v.widgets.active.corner_radius = CORNER_CONTROL;

    v
}

/// Applies Project Vane's industrial-precision visuals and typography spacing to an [`egui::Context`].
pub fn apply_vane_theme(ctx: &egui::Context) {
    ctx.set_visuals(vane_visuals());
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        style.spacing.item_spacing = egui::vec2(8.0, 8.0);
        style.spacing.button_padding = egui::vec2(12.0, 6.0);
        style.spacing.window_margin = egui::Margin::same(16);
    });
}
