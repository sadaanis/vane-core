//! 5-Zone Dockable Studio Workspace (`egui_dock 0.21.1`) with curated presets,
//! Creator <-> Pro/AAA progressive disclosure toggle, and JSON layout persistence.

use bevy::prelude::*;
use bevy_egui::egui;
use egui_dock::{DockState, NodeIndex, Style};
use serde::{Deserialize, Serialize};
use vane_ui_theme::tokens;

use crate::StudioError;

/// Progressive complexity mode exposing either beginner-clean Creator tools or full Pro/AAA tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum StudioExperienceMode {
    /// Creator mode: uncluttered essentials (Hierarchy, Viewport, Inspector, Assets, Console).
    #[default]
    Creator,
    /// Pro/AAA mode: full shader/WESL authoring, profiler budgets, LUFS mixer, MCP audit & Net Lab.
    ProAaa,
}

/// Curated 5-zone dockable layout presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum StudioWorkspacePreset {
    /// Clean 5-zone creator workspace.
    #[default]
    Creator,
    /// Full Pro/AAA engineering layout with Shader, Profiler, Mixer, and MCP tabs docked.
    ProAaa,
    /// Dedicated `Ctrl+F5` Multiplayer Lab + Net/Desync Scrubber layout.
    MultiplayerLab,
    /// Focused Shader & Color Grading layout with Material Graph + WESL Editor docked.
    ShaderGrading,
}

/// Identifiers for every dockable tab inside the Vane VANTAGE IDE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudioTab {
    /// Dual Scene Hierarchy / `128 m` spatial cell tree.
    Hierarchy,
    /// Primary 3D Viewport + live performance budget pill.
    Viewport,
    /// Context-sensitive property & HDR grading Inspector.
    Inspector,
    /// Node-based Material Graph -> `WESL` compiler.
    MaterialGraph,
    /// Live `WESL` / `WGSL` editor with `vane-shader-guard` diagnostics.
    WeslEditor,
    /// Project Asset Browser & `blake3` CAS previewer.
    Assets,
    /// Console ring buffer + Bevy `FallbackErrorHandler` fault isolation viewer.
    Console,
    /// Live Frame Profiler & VRAM/draw-call budget monitor.
    Profiler,
    /// Multi-bus Audio Mixer & EBU R128 integrated `LUFS` meter.
    AudioMixer,
    /// Embedded Vane MCP Server Audit & atomic Undo log.
    McpAudit,
    /// `Ctrl+F5` Multiplayer Lab & deterministic Rollback Frame Scrubber.
    MultiplayerLab,
    /// 4-step Ed25519 signing & CAS Publish Wizard.
    PublishWizard,
}

impl StudioTab {
    /// Display title rendered inside `egui_dock` tab headers.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Hierarchy => "Hierarchy",
            Self::Viewport => "Viewport",
            Self::Inspector => "Inspector",
            Self::MaterialGraph => "Material Graph",
            Self::WeslEditor => "WESL Editor",
            Self::Assets => "Assets",
            Self::Console => "Console",
            Self::Profiler => "Profiler",
            Self::AudioMixer => "Audio Mixer",
            Self::McpAudit => "Vane MCP",
            Self::MultiplayerLab => "Multiplayer Lab",
            Self::PublishWizard => "Publish",
        }
    }
}

/// Persistent Studio layout & progressive mode state resource.
#[derive(Resource, Debug, Clone)]
pub struct StudioLayoutState {
    /// Active progressive complexity mode (`Creator` vs `ProAaa`).
    pub mode: StudioExperienceMode,
    /// Currently selected layout preset.
    pub active_preset: StudioWorkspacePreset,
    /// Live `egui_dock` 5-zone tree state.
    pub dock_state: DockState<StudioTab>,
}

impl Default for StudioLayoutState {
    fn default() -> Self {
        Self::from_preset(StudioWorkspacePreset::ProAaa)
    }
}

impl StudioLayoutState {
    /// Constructs a 5-zone dockable layout from a curated [`StudioWorkspacePreset`].
    pub fn from_preset(preset: StudioWorkspacePreset) -> Self {
        let mut dock_state = DockState::new(match preset {
            StudioWorkspacePreset::Creator => vec![StudioTab::Viewport],
            StudioWorkspacePreset::ProAaa => vec![StudioTab::Viewport, StudioTab::MaterialGraph],
            StudioWorkspacePreset::MultiplayerLab => {
                vec![StudioTab::Viewport, StudioTab::MultiplayerLab]
            }
            StudioWorkspacePreset::ShaderGrading => {
                vec![
                    StudioTab::Viewport,
                    StudioTab::MaterialGraph,
                    StudioTab::WeslEditor,
                ]
            }
        });

        let surface = dock_state.main_surface_mut();
        // Split 1: Left zone (Hierarchy), ~18% width.
        let [center_right, _left] =
            surface.split_left(NodeIndex::root(), 0.18, vec![StudioTab::Hierarchy]);

        // Split 2: Right zone (Inspector + mode tabs), ~24% of remaining width.
        let right_tabs = match preset {
            StudioWorkspacePreset::Creator => vec![StudioTab::Inspector, StudioTab::PublishWizard],
            StudioWorkspacePreset::ProAaa => {
                vec![
                    StudioTab::Inspector,
                    StudioTab::WeslEditor,
                    StudioTab::PublishWizard,
                ]
            }
            StudioWorkspacePreset::MultiplayerLab => {
                vec![StudioTab::Inspector, StudioTab::McpAudit]
            }
            StudioWorkspacePreset::ShaderGrading => {
                vec![StudioTab::Inspector, StudioTab::PublishWizard]
            }
        };
        let [center_bottom, _right] = surface.split_right(center_right, 0.76, right_tabs);

        // Split 3: Bottom drawer across center (Assets, Console, + Pro tools).
        let bottom_tabs = match preset {
            StudioWorkspacePreset::Creator => vec![StudioTab::Assets, StudioTab::Console],
            StudioWorkspacePreset::ProAaa => vec![
                StudioTab::Assets,
                StudioTab::Console,
                StudioTab::Profiler,
                StudioTab::AudioMixer,
                StudioTab::McpAudit,
                StudioTab::MultiplayerLab,
            ],
            StudioWorkspacePreset::MultiplayerLab => {
                vec![StudioTab::Console, StudioTab::Profiler, StudioTab::McpAudit]
            }
            StudioWorkspacePreset::ShaderGrading => {
                vec![StudioTab::Console, StudioTab::Profiler, StudioTab::Assets]
            }
        };
        let [_center, _bottom] = surface.split_below(center_bottom, 0.72, bottom_tabs);

        let mode = match preset {
            StudioWorkspacePreset::Creator => StudioExperienceMode::Creator,
            StudioWorkspacePreset::ProAaa
            | StudioWorkspacePreset::MultiplayerLab
            | StudioWorkspacePreset::ShaderGrading => StudioExperienceMode::ProAaa,
        };

        Self {
            mode,
            active_preset: preset,
            dock_state,
        }
    }

    /// Switches between [`StudioExperienceMode::Creator`] and [`StudioExperienceMode::ProAaa`]
    /// while preserving a coherent curated layout.
    pub fn set_experience_mode(&mut self, mode: StudioExperienceMode) {
        self.mode = mode;
        let preset = match mode {
            StudioExperienceMode::Creator => StudioWorkspacePreset::Creator,
            StudioExperienceMode::ProAaa => StudioWorkspacePreset::ProAaa,
        };
        *self = Self::from_preset(preset);
    }

    /// Returns all tabs currently docked anywhere across all surfaces.
    pub fn docked_tabs(&self) -> Vec<StudioTab> {
        self.dock_state
            .iter_all_tabs()
            .map(|(_, tab)| *tab)
            .collect()
    }

    /// Serializes `dock_state` to canonical pretty JSON for disk persistence.
    ///
    /// # Errors
    /// Returns [`StudioError::LayoutSerialization`] if `serde_json` fails.
    pub fn serialize_layout_json(&self) -> Result<String, StudioError> {
        let mut normalized = self.dock_state.clone();
        for surface in normalized.iter_surfaces_mut() {
            if let Some(tree) = surface.node_tree_mut() {
                for node in tree.iter_mut() {
                    node.set_rect(egui::Rect::ZERO);
                    if let egui_dock::Node::Leaf(leaf) = node {
                        leaf.viewport = egui::Rect::ZERO;
                    }
                }
            }
        }
        serde_json::to_string_pretty(&normalized)
            .map_err(|err| StudioError::LayoutSerialization(err.to_string()))
    }

    /// Restores `dock_state` from JSON previously saved via [`Self::serialize_layout_json`].
    ///
    /// # Errors
    /// Returns [`StudioError::LayoutSerialization`] if the JSON is malformed.
    pub fn deserialize_layout_json(&mut self, json: &str) -> Result<(), StudioError> {
        let parsed: DockState<StudioTab> = serde_json::from_str(json)
            .map_err(|err| StudioError::LayoutSerialization(err.to_string()))?;
        self.dock_state = parsed;
        Ok(())
    }
}

/// Builds an `egui_dock::Style` styled with `vane-ui-theme` obsidian-slate & teal tokens.
pub fn studio_dock_style(egui_style: &egui::Style) -> Style {
    let mut style = Style::from_egui(egui_style);
    style.main_surface_border_stroke = egui::Stroke::new(1.0, tokens::COLOR_BORDER_SUBTLE);
    style.tab_bar.bg_fill = tokens::COLOR_BG_SURFACE;
    style.tab_bar.hline_color = tokens::COLOR_BORDER_SUBTLE;
    style.tab.active.bg_fill = tokens::COLOR_BG_ELEVATED;
    style.tab.active.text_color = tokens::COLOR_TEXT_PRIMARY;
    style.tab.inactive.bg_fill = tokens::COLOR_BG_CANVAS;
    style.tab.inactive.text_color = tokens::COLOR_TEXT_MUTED;
    style.tab.focused.bg_fill = tokens::COLOR_BG_ELEVATED;
    style.tab.focused.text_color = tokens::COLOR_ACCENT_PRIMARY;
    style.separator.color_idle = tokens::COLOR_BORDER_SUBTLE;
    style.separator.color_hovered = tokens::COLOR_ACCENT_PRIMARY;
    style.separator.color_dragged = tokens::COLOR_ACCENT_HOVER;
    style
}
