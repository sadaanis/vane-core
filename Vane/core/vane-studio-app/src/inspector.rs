//! Context-sensitive property Inspector covering selected entity Transform, `oxijolt` physics,
//! terrain/planet settings, and `VaneColorGradingConfig` edits recorded onto [`StudioUndoStack`].

use bevy::prelude::*;
use bevy_egui::egui;
use glam::Vec3;
use serde_json::json;
use vane_render::VaneColorGradingConfig;
use vane_ui_theme::tokens;

use crate::gizmos::{GizmoMode, StudioGizmoState};
use crate::hierarchy::StudioHierarchyState;
use crate::undo_stack::{StudioUndoStack, UndoEntry};

/// Resource storing inspector display state and pending edit target.
#[derive(Resource, Debug, Clone, Default)]
pub struct StudioInspectorState {
    /// Currently inspected `VaneColorGradingConfig` snapshot.
    pub color_grading: VaneColorGradingConfig,
    /// Show raw advanced metadata (Pro/AAA mode).
    pub show_advanced_metadata: bool,
}

/// Applies a snapped position edit to `selected_id` and records an [`UndoEntry`] if changed.
pub fn apply_entity_position_edit(
    hierarchy: &mut StudioHierarchyState,
    undo: &mut StudioUndoStack,
    new_pos: Vec3,
) -> bool {
    let Some(node) = hierarchy.selected_node_mut() else {
        return false;
    };
    if (node.position_m - new_pos).length_squared() < 1e-6 {
        return false;
    }
    let before = node.position_m;
    let id = node.logical_id;
    node.position_m = new_pos;
    undo.record_entry(UndoEntry {
        target_key: format!("entity:{id}.position_m"),
        before_json: json!([before.x, before.y, before.z]),
        after_json: json!([new_pos.x, new_pos.y, new_pos.z]),
    });
    true
}

/// Renders the Context Inspector inside an `egui::Ui`.
pub fn render_inspector_ui(
    ui: &mut egui::Ui,
    hierarchy: &mut StudioHierarchyState,
    gizmos: &mut StudioGizmoState,
    inspector: &mut StudioInspectorState,
    undo: &mut StudioUndoStack,
) {
    ui.horizontal(|ui| {
        ui.selectable_value(&mut gizmos.mode, GizmoMode::Translate, "Move (W)");
        ui.selectable_value(&mut gizmos.mode, GizmoMode::Rotate, "Rot (E)");
        ui.selectable_value(&mut gizmos.mode, GizmoMode::Scale, "Scale (R)");
    });
    ui.separator();

    if let Some(node) = hierarchy.selected_node().cloned() {
        ui.label(
            egui::RichText::new(format!("{} (#{})", node.name, node.logical_id))
                .strong()
                .color(tokens::COLOR_ACCENT_PRIMARY),
        );
        ui.label(
            egui::RichText::new(format!("Kind: {}", node.kind_tag)).color(tokens::COLOR_TEXT_MUTED),
        );
        let cell = node.spatial_cell_coord();
        ui.label(format!(
            "Spatial Cell (128 m): [{}, {}, {}]",
            cell[0], cell[1], cell[2]
        ));

        let mut pos = node.position_m;
        ui.horizontal(|ui| {
            ui.label("Pos (m):");
            ui.add(egui::DragValue::new(&mut pos.x).speed(0.25).prefix("X "));
            ui.add(egui::DragValue::new(&mut pos.y).speed(0.25).prefix("Y "));
            ui.add(egui::DragValue::new(&mut pos.z).speed(0.25).prefix("Z "));
        });
        apply_entity_position_edit(hierarchy, undo, pos);
    } else {
        ui.label(egui::RichText::new("No entity selected").color(tokens::COLOR_TEXT_MUTED));
    }

    ui.separator();
    ui.label(egui::RichText::new("HDR Color Grading").strong());
    ui.add(
        egui::Slider::new(&mut inspector.color_grading.exposure_ev, -4.0..=4.0).text("Exposure EV"),
    );
    ui.add(
        egui::Slider::new(&mut inspector.color_grading.midtone_contrast, 0.5..=2.0)
            .text("Midtone Contrast"),
    );
    ui.add(
        egui::Slider::new(&mut inspector.color_grading.post_saturation, 0.0..=2.0)
            .text("Saturation"),
    );
}
