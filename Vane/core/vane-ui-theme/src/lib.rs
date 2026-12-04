//! Industrial-precision dark visual design tokens, typography helpers, and reusable `bevy_egui`
//! widgets shared across Vane Client and Vane VANTAGE Studio.

pub mod fonts;
pub mod tokens;
pub mod widgets;

pub use tokens::{
    COLOR_ACCENT_HOVER, COLOR_ACCENT_PRIMARY, COLOR_BG_CANVAS, COLOR_BG_ELEVATED, COLOR_BG_SURFACE,
    COLOR_BORDER_SUBTLE, COLOR_STATUS_ERR, COLOR_STATUS_OK, COLOR_STATUS_WARN, COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY, CORNER_CARD, CORNER_CONTROL, CORNER_STUDIO_DENSE, HAIRLINE_STROKE,
    apply_vane_theme, rgb, rgba, vane_visuals,
};
pub use widgets::{
    StorageSegment, danger_button, keycap_hint, panel_card, ping_badge, primary_button,
    secondary_button, segmented_storage_bar, status_badge,
};
