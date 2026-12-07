//! 40 px Vane VANTAGE top command bar (`F5` Solo, `Ctrl+F5` Multiplayer Lab, Stop, Hot Reload,
//! GI Tier selector, Creator/Pro progressive toggle, and 4-step Publish Wizard trigger).

use bevy::prelude::*;
use bevy_egui::egui;
use vane_render::GiTier;
use vane_ui_theme::tokens;
use vane_ui_theme::widgets;

use crate::layout::{StudioExperienceMode, StudioLayoutState};

/// Fixed top bar height (`40.0 px`).
pub const COMMAND_BAR_HEIGHT_PX: f32 = 40.0;

/// Active playtest execution state driven by the command bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StudioPlayState {
    /// Pure edit mode (`viewport gizmos active`).
    #[default]
    Editing,
    /// `F5` local single-player Wasm + physics simulation.
    PlayingSolo,
    /// `Ctrl+F5` embedded authoritative server + 2 loopback clients Multiplayer Lab.
    PlayingMultiplayerLab,
}

/// Command bar UI intent flags emitted per frame.
#[derive(Resource, Debug, Clone)]
pub struct StudioCommandBarState {
    /// Active project/world title shown next to the `VANTAGE` brand badge.
    pub project_title: String,
    /// Current playtest mode.
    pub play_state: StudioPlayState,
    /// Selected GI ladder preset displayed in the quick toggle.
    pub gi_tier: GiTier,
    /// True during the frame the user clicked Hot Reload.
    pub trigger_hot_reload: bool,
    /// True during the frame the user clicked Publish.
    pub open_publish_wizard: bool,
}

impl Default for StudioCommandBarState {
    fn default() -> Self {
        Self {
            project_title: "Untitled Vane World".to_owned(),
            play_state: StudioPlayState::Editing,
            gi_tier: GiTier::Tier2VoxelGiModeA,
            trigger_hot_reload: false,
            open_publish_wizard: false,
        }
    }
}

/// Renders the `40 px` top command bar inside a full-width `egui::Panel::top`.
pub fn render_command_bar(
    viewport_ui: &mut egui::Ui,
    bar: &mut StudioCommandBarState,
    layout: &mut StudioLayoutState,
) {
    bar.trigger_hot_reload = false;
    bar.open_publish_wizard = false;

    egui::Panel::top("vane_vantage_command_bar")
        .exact_size(COMMAND_BAR_HEIGHT_PX)
        .frame(
            egui::Frame::NONE
                .fill(tokens::COLOR_BG_SURFACE)
                .stroke(egui::Stroke::new(1.0, tokens::COLOR_BORDER_SUBTLE))
                .inner_margin(egui::Margin::symmetric(12, 6)),
        )
        .show(viewport_ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(
                    egui::RichText::new(vane_branding::STUDIO_DISPLAY_NAME)
                        .strong()
                        .color(tokens::COLOR_ACCENT_PRIMARY),
                );
                ui.separator();
                ui.label(egui::RichText::new(&bar.project_title).color(tokens::COLOR_TEXT_PRIMARY));

                ui.add_space(16.0);
                if bar.play_state == StudioPlayState::Editing {
                    if widgets::primary_button(ui, "Play (F5)").clicked() {
                        bar.play_state = StudioPlayState::PlayingSolo;
                    }
                    if widgets::secondary_button(ui, "Net Lab (Ctrl+F5)").clicked() {
                        bar.play_state = StudioPlayState::PlayingMultiplayerLab;
                    }
                } else if widgets::danger_button(ui, "Stop").clicked() {
                    bar.play_state = StudioPlayState::Editing;
                }

                if widgets::secondary_button(ui, "Hot Reload").clicked() {
                    bar.trigger_hot_reload = true;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if widgets::primary_button(ui, "Publish").clicked() {
                        bar.open_publish_wizard = true;
                    }

                    let mode_label = match layout.mode {
                        StudioExperienceMode::Creator => "Mode: Creator",
                        StudioExperienceMode::ProAaa => "Mode: Pro/AAA",
                    };
                    if widgets::secondary_button(ui, mode_label).clicked() {
                        let next = match layout.mode {
                            StudioExperienceMode::Creator => StudioExperienceMode::ProAaa,
                            StudioExperienceMode::ProAaa => StudioExperienceMode::Creator,
                        };
                        layout.set_experience_mode(next);
                    }

                    let gi_label = match bar.gi_tier {
                        GiTier::Tier1Baked => "GI: Tier 1 Baked",
                        GiTier::Tier2VoxelGiModeA => "GI: Tier 2A Brick",
                        GiTier::Tier2VoxelGiModeB => "GI: Tier 2B Clipmap",
                        GiTier::Tier3SolariExperimental => "GI: Tier 3 RT (Exp)",
                    };
                    if widgets::secondary_button(ui, gi_label).clicked() {
                        bar.gi_tier = match bar.gi_tier {
                            GiTier::Tier1Baked => GiTier::Tier2VoxelGiModeA,
                            GiTier::Tier2VoxelGiModeA => GiTier::Tier2VoxelGiModeB,
                            GiTier::Tier2VoxelGiModeB | GiTier::Tier3SolariExperimental => {
                                GiTier::Tier1Baked
                            }
                        };
                    }
                });
            });
        });
}
