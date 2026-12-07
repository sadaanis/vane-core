//! Closed-Loop Visual Verify & Playtest MCP tools (`viewport_capture_camera`,
//! `playtest_run_scripted`, `playtest_sample_telemetry`).

use base64::Engine as _;
use glam::{DVec3, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vane_physics::{
    VaneBodyKind, VaneCollider, VanePhysicsBody, VanePhysicsConfig, VanePhysicsWorld,
    VaneTransform, VaneVelocity,
};
use vane_studio_app::{StudioHierarchyState, StudioProfilerState, StudioViewportState};
use vane_terrain::TerrainCell128;

use crate::McpError;

/// Parameters for `viewport_capture_camera`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CaptureCameraArgs {
    /// Output width in pixels (`16..=512`).
    pub width: u32,
    /// Output height in pixels (`16..=512`).
    pub height: u32,
}

/// Captured diagnostic PNG frame returned by [`viewport_capture_camera`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewportCaptureOutput {
    /// Captured image width in pixels.
    pub width: u32,
    /// Captured image height in pixels.
    pub height: u32,
    /// Base64-encoded PNG image ready for vision-capable MCP clients.
    pub png_base64: String,
    /// Raw PNG byte length.
    pub png_bytes: usize,
    /// Summary of active viewport visualization mode & entity count rendered.
    pub summary: String,
}

/// Parameters for `playtest_run_scripted`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ScriptedPlaytestArgs {
    /// Number of fixed `60 Hz` simulation ticks to advance.
    pub ticks: u32,
    /// Forward horizontal impulse (`m/s`) applied to a test probe body above terrain.
    pub probe_velocity_x: f32,
}

/// Telemetry emitted after [`playtest_run_scripted`] finishes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptedPlaytestReport {
    /// Total fixed ticks executed (`60 Hz`).
    pub executed_ticks: u32,
    /// True when the test capsule landed cleanly on `oxijolt` terrain without tunneling.
    pub probe_grounded_on_terrain: bool,
    /// Final vertical height (`y`, meters) of the physics probe.
    pub final_probe_y_m: f64,
    /// Deterministic `oxijolt` final state hash hex.
    pub physics_state_hash_hex: String,
}

/// Telemetry sampled by `playtest_sample_telemetry`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaytestTelemetrySnapshot {
    /// Current frame time (`ms`).
    pub frame_time_ms: f32,
    /// Active draw calls.
    pub draw_calls: u32,
    /// Active VRAM consumption (`MiB`).
    pub vram_used_mb: u32,
    /// Active scene entity count.
    pub entity_count: usize,
}

/// Renders a real deterministic diagnostic PNG snapshot from the active [`TerrainCell128`]
/// elevation field and [`StudioHierarchyState`] entity markers around [`StudioViewportState`].
///
/// # Errors
/// Returns [`McpError::Studio`] if PNG encoding fails.
pub fn viewport_capture_camera(
    viewport: &StudioViewportState,
    hierarchy: &StudioHierarchyState,
    terrain: &TerrainCell128,
    args: &CaptureCameraArgs,
) -> Result<ViewportCaptureOutput, McpError> {
    let w = args.width.clamp(16, 512);
    let h = args.height.clamp(16, 512);
    let mut rgba = vec![0_u8; (w as usize) * (h as usize) * 4];

    for py in 0..h {
        for px in 0..w {
            #[allow(clippy::cast_precision_loss)]
            let u = (px as f32) / (w.max(1) as f32);
            #[allow(clippy::cast_precision_loss)]
            let v = (py as f32) / (h.max(1) as f32);
            let elev = terrain.sample_height(u * 128.0, v * 128.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let shade = ((elev * 12.0 + 40.0).clamp(15.0, 220.0)) as u8;

            let idx = ((py * w + px) * 4) as usize;
            rgba[idx] = 0x0B;
            rgba[idx + 1] = shade.saturating_add(16);
            rgba[idx + 2] = shade.saturating_add(36);
            rgba[idx + 3] = 0xFF;
        }
    }

    // Stamp entity markers as bright teal (#14B8A6) pixels onto the diagnostic view.
    for node in &hierarchy.nodes {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let mx = ((node.position_m.x / 128.0).clamp(0.0, 0.99) * (w as f32)) as u32;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let my = ((node.position_m.z / 128.0).clamp(0.0, 0.99) * (h as f32)) as u32;
        for dy in 0..3_u32 {
            for dx in 0..3_u32 {
                let x = (mx + dx).min(w - 1);
                let y = (my + dy).min(h - 1);
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = 0x14;
                rgba[idx + 1] = 0xB8;
                rgba[idx + 2] = 0xA6;
                rgba[idx + 3] = 0xFF;
            }
        }
    }

    let mut png_buf = Vec::with_capacity((w * h) as usize);
    {
        let mut encoder = png::Encoder::new(&mut png_buf, w, h);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| McpError::Studio(format!("png header failed: {err}")))?;
        writer
            .write_image_data(&rgba)
            .map_err(|err| McpError::Studio(format!("png encode failed: {err}")))?;
    }

    let png_base64 = base64::engine::general_purpose::STANDARD.encode(&png_buf);
    Ok(ViewportCaptureOutput {
        width: w,
        height: h,
        png_bytes: png_buf.len(),
        png_base64,
        summary: format!(
            "Captured {}x{} PNG ({} entities, mode={})",
            w,
            h,
            hierarchy.nodes.len(),
            viewport.vis_mode.label()
        ),
    })
}

/// Runs a deterministic scripted playtest over real `oxijolt` physics + [`TerrainCell128`].
///
/// # Errors
/// Returns [`McpError::Studio`] if `oxijolt` physics creation or stepping fails.
pub fn playtest_run_scripted(
    terrain: &TerrainCell128,
    args: &ScriptedPlaytestArgs,
) -> Result<ScriptedPlaytestReport, McpError> {
    let mut phys = VanePhysicsWorld::new(VanePhysicsConfig::default())
        .map_err(|err| McpError::Studio(err.to_string()))?;
    terrain
        .sync_to_oxijolt(1, &mut phys)
        .map_err(|err| McpError::Studio(err.to_string()))?;

    let start_y = f64::from(terrain.sample_height(32.0, 32.0)) + 2.0;
    phys.spawn_body(
        &VanePhysicsBody {
            logical_id: 2,
            kind: VaneBodyKind::Dynamic,
            collider: VaneCollider::Sphere { radius: 0.5 },
            friction: 0.8,
            restitution: 0.0,
            linear_damping: 0.05,
            angular_damping: 0.05,
            gravity_factor: 1.0,
        },
        &VaneTransform::from_position(DVec3::new(32.0, start_y, 32.0)),
        &VaneVelocity {
            linear: Vec3::new(args.probe_velocity_x, 0.0, 0.0),
            angular: Vec3::ZERO,
        },
    )
    .map_err(|err| McpError::Studio(err.to_string()))?;

    let steps = args.ticks.clamp(1, 300);
    for _ in 0..steps {
        let _ = phys
            .step_fixed(1.0 / 60.0)
            .map_err(|err| McpError::Studio(err.to_string()))?;
    }

    let (pos, _rot, _vel) = phys
        .read_kinematics(2)
        .map_err(|err| McpError::Studio(err.to_string()))?;
    #[allow(clippy::cast_possible_truncation)]
    let ground_y = f64::from(terrain.sample_height(pos.x as f32, pos.z as f32));
    let hash = phys
        .state_hash()
        .map_err(|err| McpError::Studio(err.to_string()))?;

    Ok(ScriptedPlaytestReport {
        executed_ticks: steps,
        probe_grounded_on_terrain: (pos.y - ground_y) < 1.25 && pos.y >= ground_y - 0.1,
        final_probe_y_m: pos.y,
        physics_state_hash_hex: vane_protocol::encode_hex(&hash),
    })
}

/// Samples live Studio profiler + scene telemetry.
pub fn playtest_sample_telemetry(
    profiler: &StudioProfilerState,
    hierarchy: &StudioHierarchyState,
) -> PlaytestTelemetrySnapshot {
    PlaytestTelemetrySnapshot {
        frame_time_ms: profiler.frame_time_ms,
        draw_calls: profiler.draw_calls,
        vram_used_mb: profiler.vram_used_mb,
        entity_count: hierarchy.nodes.len(),
    }
}
