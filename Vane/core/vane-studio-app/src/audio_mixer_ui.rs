//! Multi-bus Studio Audio Mixer & live EBU R128 `LUFS` loudness meter drawer.

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};
use vane_ui_theme::tokens;

/// Canonical Project Vane integrated loudness target (`-16.0 LUFS`).
pub const VANE_TARGET_LUFS: f32 = -16.0;

/// Single mix bus channel strip inside [`StudioAudioMixerState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioBusStrip {
    /// Bus name (`"Master"`, `"Gameplay"`, `"Music"`, `"SFX"`, `"Voice"`).
    pub name: String,
    /// Fader gain in decibels (`[-60.0, +6.0] dB`).
    pub gain_db: f32,
    /// Channel mute toggle.
    pub muted: bool,
    /// Channel solo toggle.
    pub solo: bool,
}

/// Studio Audio Mixer & `LUFS` metering state resource.
#[derive(Resource, Debug, Clone, Serialize, Deserialize)]
pub struct StudioAudioMixerState {
    /// Five canonical mixer strips.
    pub buses: Vec<AudioBusStrip>,
    /// Live integrated EBU R128 loudness (`LUFS`).
    pub integrated_lufs: f32,
    /// Live sample true-peak (`dBFS`, capped at `<= -0.3 dBFS` by master brickwall limiter).
    pub true_peak_dbfs: f32,
    /// Enable Steam Audio geometry-driven occlusion & HRTF spatialization.
    pub steam_audio_occlusion: bool,
}

impl Default for StudioAudioMixerState {
    fn default() -> Self {
        Self {
            buses: vec![
                AudioBusStrip {
                    name: "Master".to_owned(),
                    gain_db: 0.0,
                    muted: false,
                    solo: false,
                },
                AudioBusStrip {
                    name: "Gameplay".to_owned(),
                    gain_db: -1.5,
                    muted: false,
                    solo: false,
                },
                AudioBusStrip {
                    name: "Music".to_owned(),
                    gain_db: -4.0,
                    muted: false,
                    solo: false,
                },
                AudioBusStrip {
                    name: "SFX".to_owned(),
                    gain_db: -2.0,
                    muted: false,
                    solo: false,
                },
                AudioBusStrip {
                    name: "Voice".to_owned(),
                    gain_db: 0.0,
                    muted: false,
                    solo: false,
                },
            ],
            integrated_lufs: VANE_TARGET_LUFS,
            true_peak_dbfs: -1.2,
            steam_audio_occlusion: true,
        }
    }
}

/// Renders the Audio Mixer & `LUFS` loudness panel inside an `egui::Ui`.
pub fn render_audio_mixer_ui(ui: &mut egui::Ui, mixer: &mut StudioAudioMixerState) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!(
                "Integrated: {:.1} LUFS (Target {:.1}) | Peak: {:.1} dBFS",
                mixer.integrated_lufs, VANE_TARGET_LUFS, mixer.true_peak_dbfs
            ))
            .color(tokens::COLOR_ACCENT_PRIMARY)
            .monospace(),
        );
        ui.checkbox(&mut mixer.steam_audio_occlusion, "Steam Audio Occlusion");
    });
    ui.separator();
    for strip in &mut mixer.buses {
        ui.horizontal(|ui| {
            ui.label(format!("{:<10}", strip.name));
            ui.add(egui::Slider::new(&mut strip.gain_db, -60.0..=6.0).suffix(" dB"));
            ui.checkbox(&mut strip.muted, "Mute");
            ui.checkbox(&mut strip.solo, "Solo");
        });
    }
}
