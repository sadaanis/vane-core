//! Real `rmcp 3.12.1` `ServerHandler` implementation & stateful [`VaneMcpDispatcher`]
//! orchestrating Scene, Terrain, Shaders, Code/Hot-Reload, Playtesting, Generative HTTP, and
//! Marketplace tools with atomic Studio Undo transaction batching.

use std::sync::{Arc, Mutex};

use rmcp::ErrorData as RmcpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vane_studio_app::{
    MaterialGraphDoc, MultiplayerLabSession, StudioAudioMixerState, StudioHierarchyState,
    StudioInspectorState, StudioMcpAuditState, StudioProfilerState, StudioUndoStack,
    StudioViewportState, StudioWeslEditorState,
};
use vane_terrain::TerrainCell128;

use crate::McpError;
use crate::tools::{code, market, materials, playtest, scene, terrain};
use crate::undo_tx::McpUndoGuard;

/// Shared Studio-side mutable state operated on by [`VaneMcpDispatcher`] & [`VaneMcpServer`].
pub struct VaneMcpWorkspaceState {
    /// Dual Scene Hierarchy / 128 m cell tree.
    pub hierarchy: StudioHierarchyState,
    /// Active `128 m` sculptable terrain cell.
    pub terrain_cell: TerrainCell128,
    /// Viewport state & camera focus.
    pub viewport: StudioViewportState,
    /// Context inspector & HDR grading state.
    pub inspector: StudioInspectorState,
    /// Node-based Material Graph state.
    pub material_graph: MaterialGraphDoc,
    /// Inline WESL/WGSL editor state.
    pub wesl_editor: StudioWeslEditorState,
    /// Audio mixer & LUFS state.
    pub audio_mixer: StudioAudioMixerState,
    /// Studio Profiler telemetry state.
    pub profiler: StudioProfilerState,
    /// Embedded `Ctrl+F5` Multiplayer Lab session.
    pub multiplayer_lab: MultiplayerLabSession,
    /// Studio Undo/Redo stack (`UndoTransaction` batching).
    pub undo: StudioUndoStack,
    /// Studio MCP audit log.
    pub audit: StudioMcpAuditState,
}

impl Default for VaneMcpWorkspaceState {
    fn default() -> Self {
        Self {
            hierarchy: StudioHierarchyState::seeded_default(),
            terrain_cell: TerrainCell128::new_flat([0, 0], 17, 2.0),
            viewport: StudioViewportState::default(),
            inspector: StudioInspectorState::default(),
            material_graph: MaterialGraphDoc::default(),
            wesl_editor: StudioWeslEditorState::default(),
            audio_mixer: StudioAudioMixerState::default(),
            profiler: StudioProfilerState::default(),
            multiplayer_lab: MultiplayerLabSession::default(),
            undo: StudioUndoStack::default(),
            audit: StudioMcpAuditState::default(),
        }
    }
}

/// Request parameters for batching multiple MCP operations inside one atomic Undo transaction.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct McpBatchStep {
    /// Registered MCP tool name.
    pub tool_name: String,
    /// JSON arguments matching that tool's schema.
    pub args: Value,
}

/// Synchronous + `rmcp`-compatible Studio MCP Dispatcher backed by a thread-safe workspace lock.
#[derive(Clone, Default)]
pub struct VaneMcpDispatcher {
    state: Arc<Mutex<VaneMcpWorkspaceState>>,
}

impl VaneMcpDispatcher {
    /// Creates a new initialized [`VaneMcpDispatcher`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrows the underlying thread-safe [`VaneMcpWorkspaceState`] mutex for verification/UI sync.
    pub fn state(&self) -> &Arc<Mutex<VaneMcpWorkspaceState>> {
        &self.state
    }

    /// Returns the full `rmcp::model::Tool` catalog advertised to connected MCP clients.
    #[must_use]
    pub fn tool_catalog() -> Vec<Tool> {
        vec![
            Tool::new(
                "scene_list_entities",
                "List entities in StudioHierarchyState",
                rmcp::object!({ "type": "object", "properties": {} }),
            ),
            Tool::new(
                "scene_spawn_entity",
                "Spawn a named entity at world coordinates (atomic Undo-tracked)",
                rmcp::object!({
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "kind_tag": { "type": "string" },
                        "position_m": { "type": "array", "items": { "type": "number" } }
                    },
                    "required": ["name", "kind_tag", "position_m"]
                }),
            )
            .with_input_schema::<scene::SpawnEntityArgs>(),
            Tool::new(
                "terrain_sculpt_stamp",
                "Apply raise/lower/flatten/crater brush onto the 128 m terrain cell",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<terrain::SculptStampArgs>(),
            Tool::new(
                "shader_validate_and_apply_wgsl",
                "Validate WGSL/WESL through vane-shader-guard and apply if safe",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<materials::ApplyWgslArgs>(),
            Tool::new(
                "viewport_capture_camera",
                "Capture diagnostic PNG framebuffer of the live 3D terrain & entities",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<playtest::CaptureCameraArgs>(),
            Tool::new(
                "playtest_run_scripted",
                "Step deterministic oxijolt playtest physics over the terrain cell",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<playtest::ScriptedPlaytestArgs>(),
            Tool::new(
                "playtest_sample_telemetry",
                "Read Studio frame time, draw calls, VRAM, and entity counts",
                rmcp::object!({ "type": "object", "properties": {} }),
            ),
            Tool::new(
                "net_run_multiplayer_lab",
                "Run 1-server + 2-loopback-client deterministic net emulation session",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<code::RunMultiplayerLabArgs>(),
            Tool::new(
                "market_search_packages",
                "Search curated Vane Starter Kit & Marketplace packages",
                rmcp::object!({ "type": "object" }),
            )
            .with_input_schema::<market::MarketSearchArgs>(),
        ]
    }

    /// Executes an ordered slice of MCP tool calls inside **one single atomic** Studio Undo
    /// transaction (`UndoTransaction`), rolling back staged undo entries if any step errors.
    ///
    /// # Errors
    /// Returns [`McpError`] on tool argument mismatch or shader/execution failure.
    pub fn execute_atomic_batch(
        &self,
        label: &str,
        caller: &str,
        steps: &[McpBatchStep],
    ) -> Result<Vec<Value>, McpError> {
        let mut ws = self
            .state
            .lock()
            .map_err(|_| McpError::Studio("mcp workspace mutex poisoned".to_owned()))?;
        let state = &mut *ws;
        let summary = format!("{} ops", steps.len());

        let (results, _tx) = McpUndoGuard::run_atomic(
            &mut state.undo,
            &mut state.audit,
            label,
            caller,
            summary,
            |undo_ref| {
                let mut out = Vec::with_capacity(steps.len());
                for step in steps {
                    out.push(dispatch_inner_with_undo(
                        &mut state.hierarchy,
                        &mut state.terrain_cell,
                        &state.viewport,
                        &mut state.inspector,
                        &mut state.wesl_editor,
                        &mut state.audio_mixer,
                        &state.profiler,
                        &mut state.multiplayer_lab,
                        undo_ref,
                        &step.tool_name,
                        &step.args,
                    )?);
                }
                Ok(out)
            },
        )?;
        Ok(results)
    }

    /// Invokes a single MCP tool call wrapped in its own atomic Studio Undo transaction + audit row.
    ///
    /// # Errors
    /// Returns [`McpError`] if arguments fail JSON deserialization or tool execution errors.
    pub fn invoke_tool(
        &self,
        tool_name: &str,
        args: &Value,
        caller: &str,
    ) -> Result<Value, McpError> {
        let step = McpBatchStep {
            tool_name: tool_name.to_owned(),
            args: args.clone(),
        };
        let mut res = self.execute_atomic_batch(tool_name, caller, &[step])?;
        Ok(res.pop().unwrap_or(Value::Null))
    }
}

#[allow(clippy::too_many_lines)]
fn dispatch_inner_with_undo(
    hierarchy: &mut StudioHierarchyState,
    terrain_cell: &mut TerrainCell128,
    viewport: &StudioViewportState,
    inspector: &mut StudioInspectorState,
    wesl_editor: &mut StudioWeslEditorState,
    audio_mixer: &mut StudioAudioMixerState,
    profiler: &StudioProfilerState,
    multiplayer_lab: &mut MultiplayerLabSession,
    undo: &mut vane_studio_app::StudioUndoStack,
    tool_name: &str,
    args: &Value,
) -> Result<Value, McpError> {
    match tool_name {
        "scene_list_entities" => Ok(json!(scene::scene_list_entities(hierarchy))),
        "scene_spawn_entity" => {
            let parsed: scene::SpawnEntityArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            Ok(json!(scene::scene_spawn_entity(hierarchy, undo, &parsed)))
        }
        "scene_set_transform" => {
            let parsed: scene::SetTransformArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            scene::scene_set_transform(hierarchy, undo, &parsed)?;
            Ok(json!({ "ok": true }))
        }
        "scene_delete_entity" => {
            let id = args
                .get("logical_id")
                .and_then(Value::as_u64)
                .ok_or_else(|| McpError::InvalidArgs("missing `logical_id`".to_owned()))?;
            scene::scene_delete_entity(hierarchy, undo, id)?;
            Ok(json!({ "deleted": id }))
        }
        "terrain_sculpt_stamp" => {
            let parsed: terrain::SculptStampArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            let h = terrain::terrain_sculpt_stamp(terrain_cell, undo, &parsed);
            Ok(json!({ "center_height_m": h }))
        }
        "terrain_cut_cave_hole" => {
            let parsed: terrain::CaveHoleArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            terrain::terrain_cut_cave_hole(terrain_cell, undo, &parsed);
            Ok(json!({ "ok": true }))
        }
        "shader_validate_and_apply_wgsl" => {
            let parsed: materials::ApplyWgslArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            materials::shader_validate_and_apply_wgsl(wesl_editor, undo, &parsed)?;
            Ok(json!({ "validated": true }))
        }
        "lighting_set_grading" => {
            let parsed: materials::SetGradingArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            materials::lighting_set_grading(inspector, undo, &parsed);
            Ok(json!({ "ok": true }))
        }
        "audio_set_bus_gain" => {
            let parsed: materials::SetAudioBusArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            materials::audio_set_bus_gain(audio_mixer, undo, &parsed)?;
            Ok(json!({ "ok": true }))
        }
        "viewport_capture_camera" => {
            let parsed: playtest::CaptureCameraArgs = serde_json::from_value(args.clone())
                .unwrap_or(playtest::CaptureCameraArgs {
                    width: 64,
                    height: 64,
                });
            let out =
                playtest::viewport_capture_camera(viewport, hierarchy, terrain_cell, &parsed)?;
            Ok(json!(out))
        }
        "playtest_run_scripted" => {
            let parsed: playtest::ScriptedPlaytestArgs = serde_json::from_value(args.clone())
                .unwrap_or(playtest::ScriptedPlaytestArgs {
                    ticks: 90,
                    probe_velocity_x: 2.0,
                });
            let report = playtest::playtest_run_scripted(terrain_cell, &parsed)?;
            Ok(json!(report))
        }
        "playtest_sample_telemetry" => Ok(json!(playtest::playtest_sample_telemetry(
            profiler, hierarchy
        ))),
        "net_run_multiplayer_lab" => {
            let parsed: code::RunMultiplayerLabArgs = serde_json::from_value(args.clone())
                .map_err(|err| McpError::InvalidArgs(err.to_string()))?;
            Ok(json!(code::net_run_multiplayer_lab(
                multiplayer_lab,
                &parsed
            )))
        }
        "market_search_packages" => {
            let parsed: market::MarketSearchArgs =
                serde_json::from_value(args.clone()).unwrap_or(market::MarketSearchArgs {
                    query: String::new(),
                });
            Ok(json!(market::market_search_packages(&parsed)))
        }
        other => Err(McpError::NotFound(format!("unknown MCP tool `{other}`"))),
    }
}

/// Real `rmcp 3.12.1` `ServerHandler` wrapping [`VaneMcpDispatcher`] for stdio / Streamable HTTP
/// MCP connections into Vane VANTAGE Studio.
#[derive(Clone, Default)]
pub struct VaneMcpServer {
    dispatcher: VaneMcpDispatcher,
}

impl VaneMcpServer {
    /// Creates an MCP server handler wrapping `dispatcher`.
    pub fn new(dispatcher: VaneMcpDispatcher) -> Self {
        Self { dispatcher }
    }

    /// Returns a reference to the underlying [`VaneMcpDispatcher`].
    pub fn dispatcher(&self) -> &VaneMcpDispatcher {
        &self.dispatcher
    }
}

impl ServerHandler for VaneMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Vane VANTAGE Embedded MCP Server: inspect/edit scenes, sculpt terrain, author guard-validated WESL shaders, run oxijolt playtests, and ingest generative assets with atomic Studio Undo.",
        )
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> impl std::future::Future<Output = Result<ListToolsResult, RmcpError>> + Send + '_ {
        std::future::ready(Ok(ListToolsResult::with_all_items(
            VaneMcpDispatcher::tool_catalog(),
        )))
    }

    fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> impl std::future::Future<Output = Result<CallToolResponse, RmcpError>> + Send + '_ {
        let args_val = Value::Object(request.arguments.unwrap_or_default());
        std::future::ready(
            match self
                .dispatcher
                .invoke_tool(&request.name, &args_val, "rmcp-client")
            {
                Ok(val) => Ok(CallToolResponse::from(CallToolResult::success(vec![
                    ContentBlock::text(val.to_string()),
                ]))),
                Err(err) => Ok(CallToolResponse::from(CallToolResult::error(vec![
                    ContentBlock::text(err.to_string()),
                ]))),
            },
        )
    }
}
