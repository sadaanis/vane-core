//! Sub-2-Second 4-Stage Join Overlay (`1. QUIC+Biscuit -> 2. Fetching P0 Spawn Cell -> 3.
//! Validating Shaders/Wasm -> 4. Spawning`).

use std::time::Instant;

use bevy::prelude::Resource;
use bevy_egui::egui;
use vane_ui_theme::fonts::{heading, mono_metric, muted};
use vane_ui_theme::{
    COLOR_ACCENT_PRIMARY, COLOR_STATUS_OK, COLOR_TEXT_MUTED, panel_card, secondary_button,
    status_badge,
};

/// Canonical 4 stages of the sub-2-second world join pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JoinStage {
    /// Stage 1: Establishing `iroh` QUIC tunnel & offline Ed25519 Biscuit handshake.
    QuicAndBiscuit = 1,
    /// Stage 2: Streaming P0 spawn-critical cell meshes, low-mip KTX2, and colliders.
    FetchingP0SpawnCell = 2,
    /// Stage 3: Static `vane-shader-guard` verification & Cranelift `.cwasm` AOT instantiation.
    ValidatingShadersAndWasm = 3,
    /// Stage 4: Spawning local entity into authoritative 60 Hz simulation.
    Spawning = 4,
}

impl JoinStage {
    /// Ordered array of all 4 join pipeline stages.
    pub const ALL: [Self; 4] = [
        Self::QuicAndBiscuit,
        Self::FetchingP0SpawnCell,
        Self::ValidatingShadersAndWasm,
        Self::Spawning,
    ];

    /// Human-readable step label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::QuicAndBiscuit => "1. QUIC + Biscuit Handshake",
            Self::FetchingP0SpawnCell => "2. Fetching P0 Spawn Cell",
            Self::ValidatingShadersAndWasm => "3. Validating Shaders / Wasm",
            Self::Spawning => "4. Spawning",
        }
    }

    /// Fractional progress in `[0.25, 1.0]`.
    pub const fn progress_fraction(self) -> f32 {
        match self {
            Self::QuicAndBiscuit => 0.25,
            Self::FetchingP0SpawnCell => 0.50,
            Self::ValidatingShadersAndWasm => 0.75,
            Self::Spawning => 1.0,
        }
    }
}

/// Active state of the 4-stage Join Overlay.
#[derive(Debug, Clone, Default, Resource)]
pub struct JoinOverlayState {
    /// Target server endpoint currently being joined (`None` = overlay hidden).
    pub target_endpoint: Option<String>,
    /// Current join stage.
    pub stage: Option<JoinStage>,
    /// Timestamp when the join began (for sub-2-second elapsed readout).
    pub started_at: Option<Instant>,
}

impl JoinOverlayState {
    /// Begins a new join flow at Stage 1 (`QUIC + Biscuit`).
    pub fn begin(&mut self, endpoint_id: impl Into<String>) {
        self.target_endpoint = Some(endpoint_id.into());
        self.stage = Some(JoinStage::QuicAndBiscuit);
        self.started_at = Some(Instant::now());
    }

    /// Advances to a specific [`JoinStage`].
    pub const fn advance(&mut self, stage: JoinStage) {
        self.stage = Some(stage);
    }

    /// Cancels or completes the join overlay cleanly.
    pub fn clear(&mut self) {
        self.target_endpoint = None;
        self.stage = None;
        self.started_at = None;
    }

    /// Returns `true` while the join overlay is visible.
    pub const fn is_active(&self) -> bool {
        self.target_endpoint.is_some() && self.stage.is_some()
    }
}

/// Renders the centered 4-stage Join Overlay modal if active. Returns `true` if Cancel was clicked.
pub fn render_join_overlay(ctx: &egui::Context, state: &mut JoinOverlayState) -> bool {
    let (Some(target), Some(current_stage)) = (state.target_endpoint.clone(), state.stage) else {
        return false;
    };

    let elapsed_ms = state.started_at.map_or(0, |t| t.elapsed().as_millis());
    let mut cancelled = false;

    egui::Area::new(egui::Id::new("vane_join_overlay_area"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            panel_card(ui, |ui| {
                ui.set_min_width(420.0);
                ui.horizontal(|ui| {
                    ui.label(heading("Joining Experience"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(mono_metric(format!("{elapsed_ms} ms")));
                    });
                });
                ui.label(muted(format!("Target: vane://join/{target}")));
                ui.add_space(10.0);

                ui.add(
                    egui::ProgressBar::new(current_stage.progress_fraction())
                        .fill(COLOR_ACCENT_PRIMARY),
                );
                ui.add_space(8.0);

                for stage in JoinStage::ALL {
                    ui.horizontal(|ui| {
                        match stage.cmp(&current_stage) {
                            std::cmp::Ordering::Less => status_badge(ui, "DONE", COLOR_STATUS_OK),
                            std::cmp::Ordering::Equal => {
                                status_badge(ui, "ACTIVE", COLOR_ACCENT_PRIMARY);
                            }
                            std::cmp::Ordering::Greater => {
                                status_badge(ui, "WAIT", COLOR_TEXT_MUTED);
                            }
                        }
                        ui.label(stage.label());
                    });
                }

                ui.add_space(10.0);
                if secondary_button(ui, "Cancel Join").clicked() {
                    cancelled = true;
                }
            });
        });

    if cancelled {
        state.clear();
    }
    cancelled
}
