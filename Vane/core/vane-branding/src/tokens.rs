//! Aerospace-precision visual design tokens shared across Vane Client, Vane VANTAGE, and Web.

/// An 8-bit sRGB color triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rgb8 {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
}

impl Rgb8 {
    /// Creates an [`Rgb8`] from 8-bit channels.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Converts the color into normalized `[0.0, 1.0]` floating-point RGB channels.
    #[must_use]
    pub fn to_f32_array(self) -> [f32; 3] {
        [
            f32::from(self.r) / 255.0,
            f32::from(self.g) / 255.0,
            f32::from(self.b) / 255.0,
        ]
    }
}

/// Primary dark obsidian viewport backdrop (`#0B0F14`).
pub const BG_CANVAS: Rgb8 = Rgb8::new(0x0B, 0x0F, 0x14);

/// Sidebar rail, server rows, inspector panels, and modal cards (`#121821`).
pub const BG_SURFACE: Rgb8 = Rgb8::new(0x12, 0x18, 0x21);

/// Hovered list items, active tabs, dropdown popovers, inputs, and tooltips (`#1A2330`).
pub const BG_ELEVATED: Rgb8 = Rgb8::new(0x1A, 0x23, 0x30);

/// 1 px hairline panel dividers and resting button outlines (`#263244`).
pub const BORDER_SUBTLE: Rgb8 = Rgb8::new(0x26, 0x32, 0x44);

/// Primary Teal 500 CTA, active nav indicator, selection rings, progress fills (`#14B8A6`).
pub const ACCENT_PRIMARY: Rgb8 = Rgb8::new(0x14, 0xB8, 0xA6);

/// Hover Teal 400 CTA, focused input rings, active gizmo highlight (`#2DD4BF`).
pub const ACCENT_HOVER: Rgb8 = Rgb8::new(0x2D, 0xD4, 0xBF);

/// Healthy latency / OK status indicator (`#22C55E`).
pub const STATUS_OK: Rgb8 = Rgb8::new(0x22, 0xC5, 0x5E);

/// Warning latency / budget approaching ceiling (`#F59E0B`).
pub const STATUS_WARN: Rgb8 = Rgb8::new(0xF5, 0x9E, 0x0B);

/// Error / disconnect / GPU TDR alert (`#EF4444`).
pub const STATUS_ERR: Rgb8 = Rgb8::new(0xEF, 0x44, 0x44);

/// High-contrast primary copy (`>= 12:1` on `BG_CANVAS`, `#F1F5F9`).
pub const TEXT_PRIMARY: Rgb8 = Rgb8::new(0xF1, 0xF5, 0xF9);

/// Secondary metadata, timestamps, and subtle hints (`#94A3B8`).
pub const TEXT_MUTED: Rgb8 = Rgb8::new(0x94, 0xA3, 0xB8);

/// Base layout rhythm in logical pixels (`4 px`).
pub const GRID_UNIT_PX: f32 = 4.0;

/// Button and input corner radius in logical pixels (`6 px`).
pub const RADIUS_CONTROL_PX: f32 = 6.0;

/// Card and modal corner radius in logical pixels (`10 px`).
pub const RADIUS_CARD_PX: f32 = 10.0;

/// Dense Studio panel corner radius in logical pixels (`4 px`).
pub const RADIUS_STUDIO_DENSE_PX: f32 = 4.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_conversion_is_bounded() {
        let [r, g, b] = ACCENT_PRIMARY.to_f32_array();
        assert!((0.0..=1.0).contains(&r));
        assert!((0.0..=1.0).contains(&g));
        assert!((0.0..=1.0).contains(&b));
    }

    #[test]
    fn high_contrast_primary_text_against_canvas() {
        const {
            assert!(TEXT_PRIMARY.r > 230 && BG_CANVAS.r < 20);
            assert!(TEXT_PRIMARY.g > 230 && BG_CANVAS.g < 20);
            assert!(TEXT_PRIMARY.b > 230 && BG_CANVAS.b < 25);
        }
    }
}
