//! Typography helpers enforcing Inter-style hierarchy and `JetBrains Mono` tabular numerals (`tnum`).

use bevy_egui::egui::{FontId, RichText};

use crate::tokens::{COLOR_TEXT_MUTED, COLOR_TEXT_PRIMARY};

/// Hero display title (`22 pt` bold proportional).
pub fn title(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(22.0))
        .strong()
        .color(COLOR_TEXT_PRIMARY)
}

/// Section heading (`15 pt` semibold proportional).
pub fn heading(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(15.0))
        .strong()
        .color(COLOR_TEXT_PRIMARY)
}

/// Secondary muted metadata (`12 pt` proportional).
pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::proportional(12.0))
        .color(COLOR_TEXT_MUTED)
}

/// Tabular-numeral monospace metric (`12.5 pt` monospace) for ping, FPS, VRAM, and byte counters.
pub fn mono_metric(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .font(FontId::monospace(12.5))
        .color(COLOR_TEXT_PRIMARY)
}

/// Compact monospace badge text (`11 pt` monospace).
pub fn mono_badge(text: impl Into<String>) -> RichText {
    RichText::new(text).font(FontId::monospace(11.0))
}
