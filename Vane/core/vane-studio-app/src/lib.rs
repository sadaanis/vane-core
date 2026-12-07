//! Shared Vane VANTAGE Progressive 5-Zone Studio IDE (`bevy_egui 0.43.1` + `egui_dock 0.21.1`).
//!
//! Displays **VANTAGE** (*Vane Authoritative Native Transport & Asset Graphics Engine*) while
//! sharing `vane-core` rendering, `oxijolt` physics, `Lightyear`/`iroh` networking, `Wasmtime`,
//! terrain, and volumetrics without duplicating logic across Linux and Windows entrypoints.

pub mod assets_panel;
pub mod audio_mixer_ui;
pub mod command_bar;
pub mod console;
pub mod gizmos;
pub mod hierarchy;
pub mod hot_reload;
pub mod inspector;
pub mod layout;
pub mod material_graph;
pub mod mcp_panel;
pub mod multiplayer_lab;
pub mod profiler;
pub mod publish_wizard;
pub mod undo_stack;
pub mod viewport;
pub mod wesl_editor;

use std::path::PathBuf;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass, egui};
use egui_dock::{DockArea, TabViewer};
use thiserror::Error;
use vane_traits::WasmHostError;
use vane_ui_theme::tokens;

pub use vane_client_app::VaneClientConfig;
pub use vane_server_app::SupervisorConfig;

pub use assets_panel::{StudioAssetEntry, StudioAssetKind, StudioAssetsState};
pub use audio_mixer_ui::{AudioBusStrip, StudioAudioMixerState, VANE_TARGET_LUFS};
pub use command_bar::{COMMAND_BAR_HEIGHT_PX, StudioCommandBarState, StudioPlayState};
pub use console::{
    ConsoleEntry, ConsoleSeverity, StudioConsoleLog, drain_fallback_errors_system,
    install_studio_error_handler, studio_fallback_error_handler,
};
pub use gizmos::{GizmoMode, GizmoSpace, StudioGizmoState, draw_axis_gizmo};
pub use hierarchy::{HierarchyEntityNode, HierarchyViewMode, StudioHierarchyState};
pub use hot_reload::{HotReloadManager, HotReloadMetrics};
pub use inspector::{StudioInspectorState, apply_entity_position_edit};
pub use layout::{
    StudioExperienceMode, StudioLayoutState, StudioTab, StudioWorkspacePreset, studio_dock_style,
};
pub use material_graph::{MaterialGraphDoc, MaterialLink, MaterialNode, MaterialNodeKind};
pub use mcp_panel::{McpAuditRecord, StudioMcpAuditState};
pub use multiplayer_lab::{
    MultiplayerLabSession, NetEmulationProfile, RollbackScrubber, RollbackTickFrame,
};
pub use profiler::StudioProfilerState;
pub use publish_wizard::{PublishStep, PublishWizardState, VANE_CAS_UPLOAD_ENDPOINT};
pub use undo_stack::{StudioUndoStack, UndoEntry, UndoTransaction};
pub use viewport::{CameraNavMode, StudioViewportState, ViewportVisMode};
pub use wesl_editor::{StudioWeslEditorState, WeslDiagnostic};

/// Errors raised across Vane VANTAGE Studio subsystems.
#[derive(Debug, Error)]
pub enum StudioError {
    /// Failed to serialize or deserialize dock layout JSON.
    #[error("layout serialization error: {0}")]
    LayoutSerialization(String),
    /// Generated Material Graph or inline WESL/WGSL shader failed `vane-shader-guard`.
    #[error("shader validation failed: {0}")]
    ShaderValidation(String),
    /// `notify` filesystem watcher failed.
    #[error("file watcher error: {0}")]
    FileWatch(String),
    /// Underlying Wasmtime hot-reload or guest runtime error.
    #[error("wasm hot-reload error: {0}")]
    WasmHost(#[from] WasmHostError),
    /// Ed25519 manifest signing or Publish Wizard preflight failure.
    #[error("publish wizard error: {0}")]
    Publish(String),
}

/// Parsed CLI options for native Vane VANTAGE launchers.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StudioCliConfig {
    /// Optional path to a `.vane` project workspace directory.
    pub project_dir: Option<PathBuf>,
    /// True when `--headless-smoke` is requested (boots IDE ECS + exits cleanly for CI).
    pub headless_smoke: bool,
}

/// Parses standard Studio CLI flags (`--project <dir>`, `--headless-smoke`).
pub fn parse_studio_cli_args<I>(args: I) -> StudioCliConfig
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = StudioCliConfig::default();
    let mut iter = args.into_iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--project" => {
                if let Some(dir) = iter.next() {
                    cfg.project_dir = Some(PathBuf::from(dir));
                }
            }
            "--headless-smoke" => cfg.headless_smoke = true,
            _ => {}
        }
    }
    cfg
}

/// Core Bevy `0.20.1` Studio IDE plugin registering resources, fault isolation (`FallbackErrorHandler`),
/// and the 5-zone `egui_dock` workspace.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneStudioAppPlugin;

impl Plugin for VaneStudioAppPlugin {
    fn build(&self, app: &mut App) {
        install_studio_error_handler(app);
        app.init_resource::<StudioCommandBarState>()
            .init_resource::<StudioLayoutState>()
            .insert_resource(StudioHierarchyState::seeded_default())
            .init_resource::<StudioViewportState>()
            .init_resource::<StudioGizmoState>()
            .init_resource::<StudioInspectorState>()
            .init_resource::<MaterialGraphDoc>()
            .init_resource::<StudioWeslEditorState>()
            .init_resource::<StudioAssetsState>()
            .init_resource::<StudioProfilerState>()
            .init_resource::<StudioAudioMixerState>()
            .init_resource::<StudioMcpAuditState>()
            .init_resource::<MultiplayerLabSession>()
            .init_resource::<PublishWizardState>()
            .init_resource::<StudioUndoStack>();

        if app.is_plugin_added::<EguiPlugin>() {
            app.add_systems(EguiPrimaryContextPass, studio_ui_system);
        }
    }
}

struct StudioDockViewer<'a> {
    hierarchy: &'a mut StudioHierarchyState,
    viewport: &'a mut StudioViewportState,
    gizmos: &'a mut StudioGizmoState,
    inspector: &'a mut StudioInspectorState,
    material_graph: &'a mut MaterialGraphDoc,
    wesl_editor: &'a mut StudioWeslEditorState,
    assets: &'a mut StudioAssetsState,
    console: &'a StudioConsoleLog,
    profiler: &'a StudioProfilerState,
    audio_mixer: &'a mut StudioAudioMixerState,
    mcp_audit: &'a mut StudioMcpAuditState,
    multiplayer_lab: &'a mut MultiplayerLabSession,
    publish_wizard: &'a mut PublishWizardState,
    undo: &'a mut StudioUndoStack,
}

impl TabViewer for StudioDockViewer<'_> {
    type Tab = StudioTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::new(tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            StudioTab::Hierarchy => hierarchy::render_hierarchy_ui(ui, self.hierarchy),
            StudioTab::Viewport => viewport::render_viewport_ui(ui, self.viewport),
            StudioTab::Inspector => inspector::render_inspector_ui(
                ui,
                self.hierarchy,
                self.gizmos,
                self.inspector,
                self.undo,
            ),
            StudioTab::MaterialGraph => {
                material_graph::render_material_graph_ui(ui, self.material_graph);
            }
            StudioTab::WeslEditor => wesl_editor::render_wesl_editor_ui(ui, self.wesl_editor),
            StudioTab::Assets => assets_panel::render_assets_ui(ui, self.assets),
            StudioTab::Console => {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for entry in self.console.entries() {
                        let c = match entry.severity {
                            ConsoleSeverity::Info => tokens::COLOR_TEXT_PRIMARY,
                            ConsoleSeverity::Warn => tokens::COLOR_STATUS_WARN,
                            ConsoleSeverity::Error => tokens::COLOR_STATUS_ERR,
                        };
                        ui.label(
                            egui::RichText::new(format!("[{}] {}", entry.source, entry.message))
                                .color(c)
                                .monospace(),
                        );
                    }
                });
            }
            StudioTab::Profiler => profiler::render_profiler_ui(ui, self.profiler),
            StudioTab::AudioMixer => audio_mixer_ui::render_audio_mixer_ui(ui, self.audio_mixer),
            StudioTab::McpAudit => {
                mcp_panel::render_mcp_audit_ui(ui, self.mcp_audit, self.undo);
            }
            StudioTab::MultiplayerLab => {
                multiplayer_lab::render_multiplayer_lab_ui(ui, self.multiplayer_lab);
            }
            StudioTab::PublishWizard => {
                publish_wizard::render_publish_wizard_ui(ui, self.publish_wizard);
            }
        }
    }
}

#[derive(SystemParam)]
struct StudioUiPanels<'w> {
    bar: ResMut<'w, StudioCommandBarState>,
    layout: ResMut<'w, StudioLayoutState>,
    hierarchy: ResMut<'w, StudioHierarchyState>,
    viewport: ResMut<'w, StudioViewportState>,
    gizmos: ResMut<'w, StudioGizmoState>,
    inspector: ResMut<'w, StudioInspectorState>,
    material_graph: ResMut<'w, MaterialGraphDoc>,
    wesl_editor: ResMut<'w, StudioWeslEditorState>,
    assets: ResMut<'w, StudioAssetsState>,
    console: Res<'w, StudioConsoleLog>,
    profiler: Res<'w, StudioProfilerState>,
    audio_mixer: ResMut<'w, StudioAudioMixerState>,
    mcp_audit: ResMut<'w, StudioMcpAuditState>,
    multiplayer_lab: ResMut<'w, MultiplayerLabSession>,
    publish_wizard: ResMut<'w, PublishWizardState>,
    undo: ResMut<'w, StudioUndoStack>,
}

fn studio_ui_system(mut contexts: EguiContexts, mut panels: StudioUiPanels) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    tokens::apply_vane_theme(ctx);

    let dock_style = studio_dock_style(ctx.global_style().as_ref());
    let mut viewport_ui = egui::Ui::new(
        ctx.clone(),
        egui::Id::new("vane_vantage_studio_viewport"),
        egui::UiBuilder::new()
            .layer_id(egui::LayerId::background())
            .max_rect(ctx.viewport_rect()),
    );

    command_bar::render_command_bar(&mut viewport_ui, &mut panels.bar, &mut panels.layout);

    let mut viewer = StudioDockViewer {
        hierarchy: &mut panels.hierarchy,
        viewport: &mut panels.viewport,
        gizmos: &mut panels.gizmos,
        inspector: &mut panels.inspector,
        material_graph: &mut panels.material_graph,
        wesl_editor: &mut panels.wesl_editor,
        assets: &mut panels.assets,
        console: &panels.console,
        profiler: &panels.profiler,
        audio_mixer: &mut panels.audio_mixer,
        mcp_audit: &mut panels.mcp_audit,
        multiplayer_lab: &mut panels.multiplayer_lab,
        publish_wizard: &mut panels.publish_wizard,
        undo: &mut panels.undo,
    };

    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(tokens::COLOR_BG_CANVAS))
        .show(&mut viewport_ui, |ui| {
            DockArea::new(&mut panels.layout.dock_state)
                .style(dock_style)
                .show_inside(ui, &mut viewer);
        });
}

/// Runs Vane VANTAGE cleanly (in `--headless-smoke` mode for CI/CLI verification, or initializing
/// the full Studio ECS workspace).
///
/// # Errors
/// Returns [`StudioError`] if Studio initialization fails.
pub fn run_vane_studio(cfg: &StudioCliConfig) -> Result<(), StudioError> {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, VaneStudioAppPlugin));
    if let Some(dir) = &cfg.project_dir
        && let Some(mut assets) = app.world_mut().get_resource_mut::<StudioAssetsState>()
    {
        assets.scan_directory(dir);
    }
    app.update();
    if cfg.headless_smoke {
        tracing::info!(
            studio = vane_branding::STUDIO_OFFICIAL_NAME,
            "Vane VANTAGE headless smoke update passed cleanly"
        );
    }
    Ok(())
}
