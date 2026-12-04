//! Reusable aerospace-precision `egui` widgets for Vane Client and Vane VANTAGE.

use bevy_egui::egui::{self, Color32, Frame, Margin, Response, RichText, Stroke, Ui, Vec2};

use crate::fonts::mono_badge;
use crate::tokens::{
    COLOR_ACCENT_PRIMARY, COLOR_BG_CANVAS, COLOR_BG_ELEVATED, COLOR_BG_SURFACE,
    COLOR_BORDER_SUBTLE, COLOR_STATUS_ERR, COLOR_STATUS_OK, COLOR_STATUS_WARN, COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY, CORNER_CARD, CORNER_CONTROL, HAIRLINE_STROKE,
};

/// Renders a primary Teal 500 CTA button (`#14B8A6` fill, dark obsidian label).
pub fn primary_button(ui: &mut Ui, label: &str) -> Response {
    let btn = egui::Button::new(RichText::new(label).strong().color(COLOR_BG_CANVAS))
        .fill(COLOR_ACCENT_PRIMARY)
        .stroke(Stroke::NONE)
        .corner_radius(CORNER_CONTROL);
    ui.add(btn)
}

/// Renders a secondary outlined button (`#1A2330` fill, 1 px `#263244` hairline).
pub fn secondary_button(ui: &mut Ui, label: &str) -> Response {
    let btn = egui::Button::new(RichText::new(label).color(COLOR_TEXT_PRIMARY))
        .fill(COLOR_BG_ELEVATED)
        .stroke(HAIRLINE_STROKE)
        .corner_radius(CORNER_CONTROL);
    ui.add(btn)
}

/// Renders a destructive / danger CTA button (`#EF4444` border + tint).
pub fn danger_button(ui: &mut Ui, label: &str) -> Response {
    let btn = egui::Button::new(RichText::new(label).strong().color(Color32::WHITE))
        .fill(COLOR_STATUS_ERR)
        .stroke(Stroke::NONE)
        .corner_radius(CORNER_CONTROL);
    ui.add(btn)
}

/// Renders a standard `#121821` elevated card container with 1 px `#263244` border and `10 px` radius.
pub fn panel_card<R>(
    ui: &mut Ui,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    Frame::new()
        .fill(COLOR_BG_SURFACE)
        .stroke(HAIRLINE_STROKE)
        .corner_radius(CORNER_CARD)
        .inner_margin(Margin::same(14))
        .show(ui, add_contents)
}

/// Renders a compact monospace status pill badge with custom accent color.
pub fn status_badge(ui: &mut Ui, label: &str, color: Color32) {
    let bg = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 32);
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CORNER_CONTROL)
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(mono_badge(label).color(color));
        });
}

/// Renders a color-coded tabular-numeral ping indicator (`< 60 ms` green, `60..130 ms` amber, `>= 130 ms` red).
pub fn ping_badge(ui: &mut Ui, rtt_ms: u32) {
    let color = if rtt_ms < 60 {
        COLOR_STATUS_OK
    } else if rtt_ms < 130 {
        COLOR_STATUS_WARN
    } else {
        COLOR_STATUS_ERR
    };
    status_badge(ui, &format!("{rtt_ms:>3} ms"), color);
}

/// Renders a keyboard shortcut keycap hint (e.g., `Ctrl+K`, `Esc`).
pub fn keycap_hint(ui: &mut Ui, keys: &str) {
    Frame::new()
        .fill(COLOR_BG_CANVAS)
        .stroke(Stroke::new(1.0, COLOR_BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(5, 1))
        .show(ui, |ui| {
            ui.label(mono_badge(keys).color(COLOR_TEXT_MUTED));
        });
}

/// One colored segment inside [`segmented_storage_bar`].
#[derive(Debug, Clone, Copy)]
pub struct StorageSegment<'a> {
    /// Segment label (e.g. `"Pinned"`, `"Cached"`, `"AOT Wasm"`).
    pub label: &'a str,
    /// Bytes occupied by this segment.
    pub bytes: u64,
    /// Fill color.
    pub color: Color32,
}

/// Renders a horizontal segmented cache utilization bar against `capacity_bytes`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Display ratio of storage bytes fits cleanly in f32"
)]
pub fn segmented_storage_bar(ui: &mut Ui, capacity_bytes: u64, segments: &[StorageSegment<'_>]) {
    let cap = capacity_bytes.max(1) as f32;
    let desired = Vec2::new(ui.available_width().max(120.0), 14.0);
    let (rect, _resp) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, CornerRadius::same(4), COLOR_BG_CANVAS);
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        HAIRLINE_STROKE,
        egui::StrokeKind::Inside,
    );

    let mut cursor_x = rect.min.x;
    for seg in segments {
        let frac = ((seg.bytes as f32) / cap).clamp(0.0, 1.0);
        let width = (rect.width() * frac).min(rect.max.x - cursor_x);
        if width > 1.0 {
            let seg_rect = egui::Rect::from_min_max(
                egui::pos2(cursor_x, rect.min.y + 1.0),
                egui::pos2(cursor_x + width, rect.max.y - 1.0),
            );
            painter.rect_filled(seg_rect, CornerRadius::same(2), seg.color);
            cursor_x += width;
        }
    }
}

use bevy_egui::egui::CornerRadius;
