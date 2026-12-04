//! Host-overlay GPU TDR (`wgpu::DeviceLost`) Quarantine Modal.
//!
//! When [`vane_shader_guard::DeviceLostTrap`] catches a GPU device-lost fault, the client exits
//! the active match immediately and surfaces this isolated top-camera modal showing the
//! quarantined shader BLAKE3 hash and offering Return to Main Menu or Report to `vane.sadaani.com`.

use bevy::prelude::Resource;
use bevy_egui::egui;
use vane_shader_guard::QuarantineIncident;
use vane_ui_theme::fonts::{heading, mono_metric, muted};
use vane_ui_theme::{
    COLOR_STATUS_ERR, COLOR_STATUS_OK, panel_card, primary_button, secondary_button, status_badge,
};

/// Host-managed state for the GPU TDR Quarantine Modal.
#[derive(Resource, Debug, Clone, Default)]
pub struct QuarantineModalState {
    /// Active incident displayed to the player (`None` = modal closed).
    pub active_incident: Option<QuarantineIncident>,
    /// `true` once the user clicks "Report to vane.sadaani.com".
    pub report_submitted: bool,
    /// `true` when the player dismisses the modal to return to the Main Menu.
    pub return_to_menu_requested: bool,
}

impl QuarantineModalState {
    /// Opens the Quarantine Modal for a persisted [`QuarantineIncident`].
    pub fn open_for_incident(&mut self, incident: QuarantineIncident) {
        self.active_incident = Some(incident);
        self.report_submitted = false;
        self.return_to_menu_requested = false;
    }

    /// Returns `true` while the Quarantine Modal is open.
    pub const fn is_open(&self) -> bool {
        self.active_incident.is_some()
    }
}

/// Renders the isolated top-camera GPU Quarantine Modal when active.
pub fn render_quarantine_modal(ctx: &egui::Context, state: &mut QuarantineModalState) {
    let Some(incident) = state.active_incident.clone() else {
        return;
    };

    egui::Area::new(egui::Id::new("vane_host_quarantine_modal"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Tooltip)
        .show(ctx, |ui| {
            panel_card(ui, |ui| {
                ui.set_min_width(480.0);
                ui.horizontal(|ui| {
                    status_badge(ui, "GPU TDR RECOVERED", COLOR_STATUS_ERR);
                    ui.label(heading("Shader Quarantined"));
                });
                ui.add_space(6.0);
                ui.label(muted(
                    "Project Vane caught a GPU driver reset (wgpu::DeviceLost), safely exited the match, and quarantined the offending shader locally.",
                ));
                ui.add_space(8.0);
                ui.label(mono_metric(format!(
                    "Shader BLAKE3: {}",
                    incident.record.shader_hash_hex
                )));
                ui.label(muted(format!("Reason: {}", incident.record.reason)));
                if let Some(world) = &incident.record.world_id {
                    ui.label(muted(format!("World: {world}")));
                }
                ui.add_space(10.0);

                ui.horizontal(|ui| {
                    if primary_button(ui, "Return to Main Menu").clicked() {
                        state.return_to_menu_requested = true;
                        state.active_incident = None;
                    }
                    if state.report_submitted {
                        status_badge(ui, "REPORT QUEUED", COLOR_STATUS_OK);
                    } else if secondary_button(ui, "Report to vane.sadaani.com").clicked() {
                        state.report_submitted = true;
                    }
                });
            });
        });
}
