//! Dual-path SDR + True HDR `ColorGrading` stack and `DebandDither` configuration.

use bevy::prelude::*;
use bevy::render::view::{ColorGrading, ColorGradingGlobal, ColorGradingSection, DebandDither};
use serde::{Deserialize, Serialize};

use crate::hdr_swapchain::HdrOutputMode;

/// Project Vane dual-path color grading configuration bridging SDR `AgX` & True HDR displays.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaneColorGradingConfig {
    /// Active target display output encoding (`SdrAgx`, `ScRgbLinearFp16`, `Hdr10Pq`, `HdrHlg`).
    pub active_output: HdrOutputMode,
    /// Global exposure offset in EV stops.
    pub exposure_ev: f32,
    /// Correlated white balance temperature offset (`0.0` = D65 neutral).
    pub temperature: f32,
    /// Green/magenta tint offset.
    pub tint: f32,
    /// Post-tonemap saturation multiplier (`1.0` = neutral).
    pub post_saturation: f32,
    /// Shadow section contrast multiplier.
    pub shadow_contrast: f32,
    /// Midtone section contrast multiplier.
    pub midtone_contrast: f32,
    /// Highlight section contrast/rolloff multiplier (`< 1.0` preserves HDR speculars smoothly).
    pub highlight_contrast: f32,
    /// Blend intensity `[0.0, 1.0]` of the active `.cube` 3D LUT when bound.
    pub lut_intensity: f32,
    /// Enable blue/interleaved noise dithering to eliminate banding on 8/10-bit skies.
    pub deband_dither_enabled: bool,
}

impl Default for VaneColorGradingConfig {
    fn default() -> Self {
        Self {
            active_output: HdrOutputMode::SdrAgx,
            exposure_ev: 0.0,
            temperature: 0.0,
            tint: 0.0,
            post_saturation: 1.0,
            shadow_contrast: 1.0,
            midtone_contrast: 1.0,
            highlight_contrast: 1.0,
            lut_intensity: 1.0,
            deband_dither_enabled: true,
        }
    }
}

impl VaneColorGradingConfig {
    /// Builds a calibrated HDR preset with extended highlight headroom.
    pub fn hdr_cinema_preset(output_mode: HdrOutputMode) -> Self {
        Self {
            active_output: output_mode,
            highlight_contrast: 0.94,
            ..Self::default()
        }
    }

    /// Converts this configuration into Bevy `0.20` [`ColorGrading`] and [`DebandDither`]
    /// components ready to attach to a 3D camera.
    pub fn to_bevy_components(&self) -> (ColorGrading, DebandDither) {
        let grading = ColorGrading {
            global: ColorGradingGlobal {
                exposure: self.exposure_ev,
                temperature: self.temperature,
                tint: self.tint,
                post_saturation: self.post_saturation,
                ..Default::default()
            },
            shadows: ColorGradingSection {
                contrast: self.shadow_contrast,
                ..Default::default()
            },
            midtones: ColorGradingSection {
                contrast: self.midtone_contrast,
                ..Default::default()
            },
            highlights: ColorGradingSection {
                contrast: self.highlight_contrast,
                ..Default::default()
            },
        };
        let dither = if self.deband_dither_enabled {
            DebandDither::Enabled
        } else {
            DebandDither::Disabled
        };
        (grading, dither)
    }
}
