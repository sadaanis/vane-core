//! Phase 15 Exit-Gate Integration Tests for Studio-only `vane-mcp` & `Vane/sdk/starter-kit`.

use std::path::PathBuf;

use base64::Engine as _;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use vane_mcp::tools::code::RunMultiplayerLabArgs;
use vane_mcp::tools::generative::{
    GenerativeEndpointConfig, GenerativeProviderKind, generate_3d_mesh_http, generate_audio_http,
    generate_texture_http,
};
use vane_mcp::tools::market::MarketSearchArgs;
use vane_mcp::tools::playtest::{
    CaptureCameraArgs, PlaytestTelemetrySnapshot, ViewportCaptureOutput,
};
use vane_mcp::{
    BrpBridgePlugin, BrpRequest, McpBatchStep, McpError, VaneMcpDispatcher, VaneMcpServer,
    dispatch_brp_json_rpc,
};
use vane_protocol::WorldManifest;
use vane_studio_app::StudioHierarchyState;

#[test]
fn exit_gate_15_1_mcp_end_to_end_level_creation_and_single_tx_undo() {
    let dispatcher = VaneMcpDispatcher::new();
    let server = VaneMcpServer::new(dispatcher.clone());
    assert!(
        rmcp::handler::server::ServerHandler::get_info(&server)
            .capabilities
            .tools
            .is_some()
    );
    assert!(VaneMcpDispatcher::tool_catalog().len() >= 9);

    // 1. Atomic multi-tool batch: spawn entity -> sculpt terrain -> apply guard-safe WGSL -> capture PNG -> oxijolt playtest.
    let results = dispatcher
        .execute_atomic_batch(
            "build_starter_outpost",
            "ai-level-architect",
            &[
                McpBatchStep {
                    tool_name: "scene_spawn_entity".to_owned(),
                    args: json!({
                        "name": "OutpostBeacon",
                        "kind_tag": "Beacon",
                        "position_m": [48.0, 6.0, 52.0]
                    }),
                },
                McpBatchStep {
                    tool_name: "terrain_sculpt_stamp".to_owned(),
                    args: json!({
                        "kind": "raise",
                        "center_xz": [48.0, 52.0],
                        "radius_m": 18.0,
                        "strength": 5.0
                    }),
                },
                McpBatchStep {
                    tool_name: "shader_validate_and_apply_wgsl".to_owned(),
                    args: json!({
                        "wgsl_source": "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.08, 0.72, 0.65, 1.0); }"
                    }),
                },
                McpBatchStep {
                    tool_name: "viewport_capture_camera".to_owned(),
                    args: json!({ "width": 64, "height": 64 }),
                },
                McpBatchStep {
                    tool_name: "playtest_run_scripted".to_owned(),
                    args: json!({ "ticks": 90, "probe_velocity_x": 1.5 }),
                },
                McpBatchStep {
                    tool_name: "playtest_sample_telemetry".to_owned(),
                    args: json!({}),
                },
            ],
        )
        .expect("atomic MCP batch creation + playtest must succeed");

    let capture: ViewportCaptureOutput =
        serde_json::from_value(results[3].clone()).expect("valid ViewportCaptureOutput");
    let png_bytes = base64::engine::general_purpose::STANDARD
        .decode(&capture.png_base64)
        .expect("valid PNG base64");
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let telemetry: PlaytestTelemetrySnapshot =
        serde_json::from_value(results[5].clone()).expect("valid telemetry");
    assert_eq!(telemetry.entity_count, 4);

    // 2. Shader Guard gate: unbounded while loop MUST be rejected cleanly!
    let bad_shader = dispatcher.invoke_tool(
        "shader_validate_and_apply_wgsl",
        &json!({
            "wgsl_source": "@fragment fn fs_main() -> @location(0) vec4<f32> { loop { } return vec4<f32>(1.0); }"
        }),
        "rogue-agent",
    );
    assert!(matches!(bad_shader, Err(McpError::ShaderGuard(_))));

    // 3. Single-transaction atomic Undo reverts the entire 6-op outpost batch!
    let mut ws = dispatcher.state().lock().expect("lock mcp workspace");
    assert_eq!(ws.undo.undo_len(), 1);
    let (label, reverted) = ws.undo.pop_undo().expect("single atomic MCP undo succeeds");
    assert_eq!(label, "mcp:build_starter_outpost");
    assert_eq!(reverted.len(), 3); // spawn + terrain stamp + wesl_editor
    assert_eq!(ws.audit.records.len(), 2);
}

#[test]
fn exit_gate_15_2_brp_json_rpc_bridge_roundtrip() {
    let mut app = bevy::prelude::App::new();
    app.add_plugins((bevy::prelude::MinimalPlugins, BrpBridgePlugin));
    app.insert_resource(StudioHierarchyState::seeded_default());
    app.update();

    let spawn_resp = dispatch_brp_json_rpc(
        app.world_mut(),
        &BrpRequest {
            jsonrpc: "2.0".to_owned(),
            id: 1,
            method: "bevy/spawn".to_owned(),
            params: json!({ "name": "BrpRadar", "kind": "Prop", "position": [12.0, 3.0, 24.0] }),
        },
    );
    assert!(spawn_resp.error.is_none());
    let new_id = spawn_resp
        .result
        .expect("spawn result")
        .get("entity")
        .and_then(serde_json::Value::as_u64)
        .expect("numeric spawned id");

    let list_resp = dispatch_brp_json_rpc(
        app.world_mut(),
        &BrpRequest {
            jsonrpc: "2.0".to_owned(),
            id: 2,
            method: "bevy/list".to_owned(),
            params: json!({}),
        },
    );
    assert!(list_resp.error.is_none());

    let get_resp = dispatch_brp_json_rpc(
        app.world_mut(),
        &BrpRequest {
            jsonrpc: "2.0".to_owned(),
            id: 3,
            method: "bevy/get".to_owned(),
            params: json!({ "entity": new_id }),
        },
    );
    assert_eq!(
        get_resp
            .result
            .expect("get result")
            .get("name")
            .and_then(serde_json::Value::as_str),
        Some("BrpRadar")
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn exit_gate_15_3_generative_http_adapter_to_ingest_pipeline() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind local mock generative server");
        let addr = listener.local_addr().expect("local addr");

        // Build test payloads: cube/prism mesh with 12 triangles, 16x16 RGBA8 texture, 1s 48kHz sine.
        let mesh_json = serde_json::to_vec(&json!({
            "positions": [
                [-1.0, -1.0,  1.0], [ 1.0, -1.0,  1.0], [ 1.0,  1.0,  1.0], [-1.0,  1.0,  1.0],
                [-1.0, -1.0, -1.0], [ 1.0, -1.0, -1.0], [ 1.0,  1.0, -1.0], [-1.0,  1.0, -1.0]
            ],
            "indices": [
                0,1,2, 0,2,3,
                5,4,7, 5,7,6,
                4,0,3, 4,3,7,
                1,5,6, 1,6,2,
                3,2,6, 3,6,7,
                4,5,1, 4,1,0
            ]
        }))
        .expect("encode mesh json");

        let tex_json = serde_json::to_vec(&json!({
            "width": 16,
            "height": 16,
            "rgba_bytes": vec![180_u8; 16 * 16 * 4]
        }))
        .expect("encode texture json");

        let pcm: Vec<f32> = (0..48_000_u32)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = (i as f32) / 48_000.0;
                (t * 440.0 * std::f32::consts::TAU).sin() * 0.25
            })
            .collect();
        let audio_json = serde_json::to_vec(&json!({
            "channels": 1,
            "sample_rate_hz": 48_000,
            "pcm_samples": pcm
        }))
        .expect("encode audio json");

        let server_task = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut req_buf = [0_u8; 4096];
                let n = sock.read(&mut req_buf).await.expect("read req");
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                let body = if req_str.starts_with("POST /mesh") {
                    &mesh_json
                } else if req_str.starts_with("POST /texture") {
                    &tex_json
                } else {
                    &audio_json
                };
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                sock.write_all(header.as_bytes()).await.expect("write hdr");
                sock.write_all(body).await.expect("write body");
            }
        });

        let mesh_report = generate_3d_mesh_http(
            &GenerativeEndpointConfig {
                provider: GenerativeProviderKind::OpenAiCompatible,
                endpoint_url: format!("http://{addr}/mesh"),
                api_key: "test-key".to_owned(),
            },
            "sci-fi cargo crate",
            "vane-3d-v1",
        )
        .await
        .expect("generative 3D mesh HTTP -> ingest succeeds");
        assert_eq!(mesh_report.lod_count, 5);
        assert!(mesh_report.uv_vertex_count > 0);
        assert!(mesh_report.oxijolt_collider_ok);

        let tex_report = generate_texture_http(
            &GenerativeEndpointConfig {
                provider: GenerativeProviderKind::ComfyUiLocal,
                endpoint_url: format!("http://{addr}/texture"),
                api_key: String::new(),
            },
            "brushed titanium normal",
            "comfy-pbr",
        )
        .await
        .expect("generative texture HTTP -> ingest succeeds");
        assert_eq!(tex_report.byte_len, 16 * 16 * 4);

        let audio_report = generate_audio_http(
            &GenerativeEndpointConfig {
                provider: GenerativeProviderKind::OpenAiCompatible,
                endpoint_url: format!("http://{addr}/audio"),
                api_key: String::new(),
            },
            "cockpit thruster hum",
            "audio-gen",
        )
        .await
        .expect("generative audio HTTP -> ebur128 -16 LUFS ingest succeeds");
        assert!(audio_report.measured_lufs.is_some());
        assert!(audio_report.calibrated_gain_linear.unwrap_or(0.0) > 0.0);

        server_task.await.expect("mock HTTP server task clean");
    });
}

#[test]
fn exit_gate_15_4_starter_sandbox_solo_and_2client_lab() {
    let sdk_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../sdk/starter-kit");
    let manifest_raw =
        std::fs::read_to_string(sdk_root.join("manifest.json")).expect("starter-kit manifest.json");
    let catalog: serde_json::Value = serde_json::from_str(&manifest_raw).expect("parse catalog");
    assert_eq!(
        catalog
            .get("packs")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(5)
    );

    // Check each Starter Kit pack JSON parses cleanly.
    for rel in [
        "humanoid_vrm/rig_profile.json",
        "suspension_vehicle/vehicle_4wheel.json",
        "acoustic_building/building_rooms.json",
        "foliage_pbr_pack/materials_8layer.json",
    ] {
        let content = std::fs::read_to_string(sdk_root.join(rel)).expect("read starter pack");
        let parsed: serde_json::Value = serde_json::from_str(&content).expect("valid pack json");
        assert!(parsed.is_object());
    }

    let world_manifest_raw =
        std::fs::read_to_string(sdk_root.join("starter_sandbox/vane-world.manifest.json"))
            .expect("read starter_sandbox manifest");
    let manifest: WorldManifest =
        serde_json::from_str(&world_manifest_raw).expect("parse WorldManifest");
    assert!(manifest.verify().is_ok());

    let dispatcher = VaneMcpDispatcher::new();
    let market_matches = dispatcher
        .invoke_tool(
            "market_search_packages",
            &serde_json::to_value(MarketSearchArgs {
                query: "vehicle".to_owned(),
            })
            .expect("serialize"),
            "starter-kit-check",
        )
        .expect("market_search_packages succeeds");
    assert_ne!(market_matches.as_array().expect("array").len(), 0);

    let lab_res = dispatcher
        .invoke_tool(
            "net_run_multiplayer_lab",
            &serde_json::to_value(RunMultiplayerLabArgs {
                tick_count: 120,
                rtt_ms: 80,
                packet_loss_pct: 1.5,
            })
            .expect("serialize"),
            "starter-kit-check",
        )
        .expect("multiplayer lab succeeds");
    assert_eq!(
        lab_res
            .get("divergent_frames")
            .and_then(serde_json::Value::as_u64),
        Some(0)
    );
    let _ = CaptureCameraArgs {
        width: 32,
        height: 32,
    };
}
