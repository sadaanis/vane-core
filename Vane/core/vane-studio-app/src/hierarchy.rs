//! Dual Scene Hierarchy & `128 m` Spatial Cell Tree (`VANE_GRID_CELL_EDGE_M`) panel.

use bevy::prelude::*;
use bevy_egui::egui;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use vane_terrain::TERRAIN_CELL_EDGE_M;
use vane_ui_theme::tokens;

/// Display mode for the Studio Hierarchy dock panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum HierarchyViewMode {
    /// Traditional parent-child entity tree.
    #[default]
    SceneTree,
    /// `128 m x 128 m x 128 m` spatial streaming cell grouping (`SpatialCellDesc` view).
    SpatialCells,
}

/// Single logical entity node displayed in the Hierarchy panel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchyEntityNode {
    /// Logical entity identifier matching `vane-physics` / `WorldManifest`.
    pub logical_id: u64,
    /// Optional parent `logical_id` for Scene Tree nesting.
    pub parent_id: Option<u64>,
    /// Human-readable display label.
    pub name: String,
    /// World-space position used for `128 m` cell assignment.
    pub position_m: Vec3,
    /// Component kind badge (e.g. `"Ship"`, `"Terrain128"`, `"Light"`, `"Camera"`).
    pub kind_tag: String,
}

impl HierarchyEntityNode {
    /// Computes the owning `[cx, cy, cz]` `128 m` spatial cell index from `position_m`.
    #[must_use]
    pub fn spatial_cell_coord(&self) -> [i32; 3] {
        #[allow(clippy::cast_possible_truncation)]
        [
            (self.position_m.x / TERRAIN_CELL_EDGE_M).floor() as i32,
            (self.position_m.y / TERRAIN_CELL_EDGE_M).floor() as i32,
            (self.position_m.z / TERRAIN_CELL_EDGE_M).floor() as i32,
        ]
    }
}

/// Resource backing the dual Scene Hierarchy / `128 m` Cell Tree panel.
#[derive(Resource, Debug, Clone, Default)]
pub struct StudioHierarchyState {
    /// Active tree grouping mode.
    pub view_mode: HierarchyViewMode,
    /// Case-insensitive substring filter.
    pub filter_text: String,
    /// Currently selected `logical_id`.
    pub selected_id: Option<u64>,
    /// Scene entities tracked in Studio.
    pub nodes: Vec<HierarchyEntityNode>,
}

impl StudioHierarchyState {
    /// Seeds a default Starter Scene layout with camera, sun light, and spawn terrain cell.
    pub fn seeded_default() -> Self {
        Self {
            view_mode: HierarchyViewMode::SceneTree,
            filter_text: String::new(),
            selected_id: Some(1),
            nodes: vec![
                HierarchyEntityNode {
                    logical_id: 1,
                    parent_id: None,
                    name: "WorldRoot".to_owned(),
                    position_m: Vec3::ZERO,
                    kind_tag: "Root".to_owned(),
                },
                HierarchyEntityNode {
                    logical_id: 2,
                    parent_id: Some(1),
                    name: "TerrainCell_0_0".to_owned(),
                    position_m: Vec3::new(64.0, 0.0, 64.0),
                    kind_tag: "Terrain128".to_owned(),
                },
                HierarchyEntityNode {
                    logical_id: 3,
                    parent_id: Some(1),
                    name: "DirectionalSun".to_owned(),
                    position_m: Vec3::new(10.0, 50.0, 10.0),
                    kind_tag: "Light".to_owned(),
                },
            ],
        }
    }

    /// Returns currently selected [`HierarchyEntityNode`] if any.
    pub fn selected_node(&self) -> Option<&HierarchyEntityNode> {
        let id = self.selected_id?;
        self.nodes.iter().find(|n| n.logical_id == id)
    }

    /// Returns a mutable reference to the currently selected [`HierarchyEntityNode`].
    pub fn selected_node_mut(&mut self) -> Option<&mut HierarchyEntityNode> {
        let id = self.selected_id?;
        self.nodes.iter_mut().find(|n| n.logical_id == id)
    }
}

/// Renders the Dual Scene Hierarchy / `128 m` Cell Tree panel inside an `egui::Ui`.
pub fn render_hierarchy_ui(ui: &mut egui::Ui, state: &mut StudioHierarchyState) {
    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.view_mode,
            HierarchyViewMode::SceneTree,
            "Scene Tree",
        );
        ui.selectable_value(
            &mut state.view_mode,
            HierarchyViewMode::SpatialCells,
            "128 m Cells",
        );
    });
    ui.add_space(4.0);
    ui.text_edit_singleline(&mut state.filter_text);
    ui.separator();

    let needle = state.filter_text.trim().to_ascii_lowercase();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for node in &state.nodes {
            if !needle.is_empty() && !node.name.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            let selected = state.selected_id == Some(node.logical_id);
            let label = match state.view_mode {
                HierarchyViewMode::SceneTree => format!("[{}] {}", node.kind_tag, node.name),
                HierarchyViewMode::SpatialCells => {
                    let c = node.spatial_cell_coord();
                    format!("[{},{},{}] {}", c[0], c[1], c[2], node.name)
                }
            };
            let text = egui::RichText::new(label).color(if selected {
                tokens::COLOR_ACCENT_PRIMARY
            } else {
                tokens::COLOR_TEXT_PRIMARY
            });
            if ui.selectable_label(selected, text).clicked() {
                state.selected_id = Some(node.logical_id);
            }
        }
    });
}
