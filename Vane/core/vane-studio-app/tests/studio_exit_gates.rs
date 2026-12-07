//! Phase 14 Exit-Gate Integration Tests for `vane-studio-app` (Vane VANTAGE IDE).

use bevy::ecs::error::BevyError;
use bevy::prelude::*;
use ed25519_dalek::SigningKey;
use glam::Vec3;
use serde_json::json;
use vane_studio_app::{
    HotReloadManager, MaterialGraphDoc, MultiplayerLabSession, NetEmulationProfile,
    PublishWizardState, StudioConsoleLog, StudioExperienceMode, StudioHierarchyState,
    StudioLayoutState, StudioTab, StudioUndoStack, StudioWorkspacePreset, UndoEntry,
    VANE_CAS_UPLOAD_ENDPOINT, VaneStudioAppPlugin, apply_entity_position_edit,
    install_studio_error_handler,
};
use vane_traits::GuestRole;
use vane_ui_theme::tokens;

const GUEST_V1_WAT: &str = r#"
(component
  (core module $m
    (memory (export "memory") 2)
    (global $seed (mut i64) (i64.const 0))
    (global $last_tick (mut i32) (i32.const 0))
    (global $bump (mut i32) (i32.const 1024))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (local.get $new_sz)))
      (local.get $ptr)
    )
    (func (export "init") (param $s i64) (global.set $seed (local.get $s)))
    (func (export "tick") (param $t i32) (param f32) (global.set $last_tick (local.get $t)))
    (func (export "save-rollback-state") (param $entity i64) (result i32)
      (i64.store (i32.const 64) (global.get $seed))
      (i32.store (i32.const 72) (global.get $last_tick))
      (i32.store (i32.const 76) (i32.const 1)) ;; V1 marker
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 16))
      (i32.const 0)
    )
    (func (export "load-rollback-state") (param $entity i64) (param $ptr i32) (param $len i32)
      (if (i32.ge_u (local.get $len) (i32.const 12))
        (then
          (global.set $seed (i64.load (local.get $ptr)))
          (global.set $last_tick (i32.load (i32.add (local.get $ptr) (i32.const 8))))
        )
      )
    )
  )
  (core instance $inst (instantiate $m))
  (alias core export $inst "memory" (core memory $mem))
  (alias core export $inst "cabi_realloc" (core func $realloc))
  (func (export "init") (param "world-seed" u64) (canon lift (core func $inst "init")))
  (func (export "tick") (param "tick-index" u32) (param "dt-secs" f32) (canon lift (core func $inst "tick")))
  (func (export "save-rollback-state") (param "entity" u64) (result (list u8))
    (canon lift (core func $inst "save-rollback-state") (memory $mem) (realloc $realloc)))
  (func (export "load-rollback-state") (param "entity" u64) (param "bytes" (list u8))
    (canon lift (core func $inst "load-rollback-state") (memory $mem) (realloc $realloc)))
)
"#;

const GUEST_V2_WAT: &str = r#"
(component
  (core module $m
    (memory (export "memory") 2)
    (global $seed (mut i64) (i64.const 0))
    (global $last_tick (mut i32) (i32.const 0))
    (global $bump (mut i32) (i32.const 1024))
    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (local.get $new_sz)))
      (local.get $ptr)
    )
    (func (export "init") (param $s i64) (global.set $seed (local.get $s)))
    (func (export "tick") (param $t i32) (param f32) (global.set $last_tick (local.get $t)))
    (func (export "save-rollback-state") (param $entity i64) (result i32)
      (i64.store (i32.const 64) (global.get $seed))
      (i32.store (i32.const 72) (global.get $last_tick))
      (i32.store (i32.const 76) (i32.const 2)) ;; V2 marker proves reloaded code!
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 16))
      (i32.const 0)
    )
    (func (export "load-rollback-state") (param $entity i64) (param $ptr i32) (param $len i32)
      (if (i32.ge_u (local.get $len) (i32.const 12))
        (then
          (global.set $seed (i64.load (local.get $ptr)))
          (global.set $last_tick (i32.load (i32.add (local.get $ptr) (i32.const 8))))
        )
      )
    )
  )
  (core instance $inst (instantiate $m))
  (alias core export $inst "memory" (core memory $mem))
  (alias core export $inst "cabi_realloc" (core func $realloc))
  (func (export "init") (param "world-seed" u64) (canon lift (core func $inst "init")))
  (func (export "tick") (param "tick-index" u32) (param "dt-secs" f32) (canon lift (core func $inst "tick")))
  (func (export "save-rollback-state") (param "entity" u64) (result (list u8))
    (canon lift (core func $inst "save-rollback-state") (memory $mem) (realloc $realloc)))
  (func (export "load-rollback-state") (param "entity" u64) (param "bytes" (list u8))
    (canon lift (core func $inst "load-rollback-state") (memory $mem) (realloc $realloc)))
)
"#;

#[test]
fn exit_gate_14_1_dock_presets_json_roundtrip_and_theme_tokens() {
    assert_eq!(tokens::COLOR_BG_CANVAS.to_array(), [0x0B, 0x0F, 0x14, 0xFF]);
    assert_eq!(
        tokens::COLOR_BG_SURFACE.to_array(),
        [0x12, 0x18, 0x21, 0xFF]
    );
    assert_eq!(
        tokens::COLOR_ACCENT_PRIMARY.to_array(),
        [0x14, 0xB8, 0xA6, 0xFF]
    );

    let presets = [
        StudioWorkspacePreset::Creator,
        StudioWorkspacePreset::ProAaa,
        StudioWorkspacePreset::MultiplayerLab,
        StudioWorkspacePreset::ShaderGrading,
    ];

    for preset in presets {
        let layout = StudioLayoutState::from_preset(preset);
        let original_tabs = layout.docked_tabs();
        assert!(original_tabs.contains(&StudioTab::Viewport));
        assert!(original_tabs.contains(&StudioTab::Hierarchy));
        assert!(original_tabs.contains(&StudioTab::Inspector));
        assert!(original_tabs.contains(&StudioTab::Console));

        let json = layout
            .serialize_layout_json()
            .expect("egui_dock DockState JSON serialization must succeed");
        let mut restored = StudioLayoutState::from_preset(StudioWorkspacePreset::Creator);
        restored
            .deserialize_layout_json(&json)
            .expect("egui_dock DockState JSON deserialization must succeed");
        assert_eq!(restored.docked_tabs(), original_tabs);
    }

    let mut toggle = StudioLayoutState::from_preset(StudioWorkspacePreset::Creator);
    assert_eq!(toggle.mode, StudioExperienceMode::Creator);
    toggle.set_experience_mode(StudioExperienceMode::ProAaa);
    assert_eq!(toggle.mode, StudioExperienceMode::ProAaa);
    assert!(toggle.docked_tabs().contains(&StudioTab::Profiler));
    assert!(toggle.docked_tabs().contains(&StudioTab::MultiplayerLab));
}

#[test]
fn exit_gate_14_2_sub_500ms_hot_reload_preserves_rollback_state_and_fault_recovery() {
    let v1_bytes = wat::parse_str(GUEST_V1_WAT).expect("parse valid V1 component WAT");
    let v2_bytes = wat::parse_str(GUEST_V2_WAT).expect("parse valid V2 component WAT");

    let mut console = StudioConsoleLog::default();
    let mut manager =
        HotReloadManager::new(GuestRole::Client).expect("StudioHotReload engine initializes");
    let seed = 0xDEAD_BEEF_CAFE_BABE_u64;

    manager
        .load_initial(&v1_bytes, seed)
        .expect("initial V1 load succeeds");
    manager
        .tick_live_host(42, 1.0 / 60.0)
        .expect("V1 tick 42 succeeds");

    // Verify sub-500 ms hot-reload from V1 -> V2 while preserving exact rollback state!
    let elapsed_ms = manager
        .reload_preserving_state(&v2_bytes, 1, seed, Some(&mut console))
        .expect("V1 -> V2 hot-reload succeeds");
    assert!(
        elapsed_ms < 500.0,
        "Studio hot-reload latency must stay < 500 ms (measured {elapsed_ms:.2} ms)"
    );
    assert_eq!(manager.metrics.successful_swaps, 1);

    let post_reload_state = manager
        .save_live_rollback_state(1)
        .expect("save_rollback_state on V2 succeeds");
    assert_eq!(post_reload_state.len(), 16);
    assert_eq!(&post_reload_state[0..8], &seed.to_le_bytes());
    assert_eq!(&post_reload_state[8..12], &42_u32.to_le_bytes());
    assert_eq!(&post_reload_state[12..16], &2_u32.to_le_bytes());

    // Fault isolation: corrupt Wasm bytes must be rejected and leave V2 live state untouched.
    let err = manager.reload_preserving_state(b"CORRUPT_WASM_BYTES", 1, seed, Some(&mut console));
    assert!(err.is_err());
    assert_eq!(manager.metrics.rejected_swaps, 1);
    assert!(console.error_count() >= 1);

    let still_alive_state = manager
        .save_live_rollback_state(1)
        .expect("surviving host still responds");
    assert_eq!(still_alive_state, post_reload_state);
}

fn failing_playtest_system() -> Result<(), BevyError> {
    Err(BevyError::from("simulated playtest crash in Studio system"))
}

#[test]
fn exit_gate_14_3_bevy_fallback_error_handler_isolates_system_failure() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, VaneStudioAppPlugin));
    install_studio_error_handler(&mut app);
    app.add_systems(Update, failing_playtest_system);

    // Must NOT panic! FallbackErrorHandler captures error and routes into StudioConsoleLog.
    app.update();

    let console = app.world().resource::<StudioConsoleLog>();
    assert!(
        console.error_count() >= 1,
        "FallbackErrorHandler must capture failing system into StudioConsoleLog"
    );
    assert!(
        console
            .entries()
            .any(|e| e.message.contains("simulated playtest crash")),
        "expected failing system error text inside StudioConsoleLog"
    );
}

#[test]
fn exit_gate_14_4_multiplayer_lab_net_emulation_and_rollback_scrubber() {
    let mut session = MultiplayerLabSession::new(
        0x5641_4E45,
        NetEmulationProfile {
            rtt_ms: 100,
            jitter_ms: 18,
            packet_loss_pct: 2.0,
        },
    );
    session.step_ticks(120);

    assert_eq!(session.current_tick, 120);
    assert_eq!(session.scrubber.divergent_frame_count(), 0);

    // Scrub backward to tick 45 and verify server == Client A == Client B bit-identically.
    let frame_45 = session
        .scrubber
        .scrub_to_tick(45)
        .expect("tick 45 exists in RollbackScrubber")
        .clone();
    assert_eq!(frame_45.tick, 45);
    assert!(frame_45.zero_divergence);
    assert_eq!(frame_45.server_hash, frame_45.client_a_hash);
    assert_eq!(frame_45.server_hash, frame_45.client_b_hash);

    // Scrub forward to tick 120 and confirm active cursor moved cleanly.
    let frame_120 = session
        .scrubber
        .scrub_to_tick(120)
        .expect("tick 120 exists")
        .clone();
    assert!(frame_120.sample_positions_x[0] > frame_45.sample_positions_x[0]);
}

#[test]
fn exit_gate_14_5_material_graph_wesl_guard_undo_tx_and_publish_wizard() {
    // Material Graph -> WESL -> vane-shader-guard
    let doc = MaterialGraphDoc::default();
    let wesl = doc
        .compile_to_wesl()
        .expect("MaterialGraphDoc must compile to guard-clean WESL/WGSL");
    assert!(wesl.contains("VaneSurfaceOut"));

    // Entity edit + Atomic Multi-Op Transaction Undo/Redo
    let mut hierarchy = StudioHierarchyState::seeded_default();
    let mut undo = StudioUndoStack::default();
    assert!(apply_entity_position_edit(
        &mut hierarchy,
        &mut undo,
        Vec3::new(10.0, 2.0, 15.0)
    ));
    assert_eq!(undo.undo_len(), 1);

    undo.begin_transaction("batch_mcp_align", "vane-mcp:align_props");
    undo.record_entry(UndoEntry {
        target_key: "entity:2.y".to_owned(),
        before_json: json!(0.0),
        after_json: json!(4.0),
    });
    undo.record_entry(UndoEntry {
        target_key: "entity:3.y".to_owned(),
        before_json: json!(50.0),
        after_json: json!(60.0),
    });
    let tx = undo.commit_transaction().expect("atomic tx committed");
    assert_eq!(tx.entries.len(), 2);
    assert_eq!(undo.undo_len(), 2);

    let (label, reverted) = undo.pop_undo().expect("undo batch tx succeeds");
    assert_eq!(label, "batch_mcp_align");
    assert_eq!(reverted.len(), 2);
    assert_eq!(reverted[0].target_key, "entity:3.y");
    let (_, replayed) = undo.pop_redo().expect("redo batch tx succeeds");
    assert_eq!(replayed[0].target_key, "entity:2.y");

    // 4-Step Publish Wizard -> Ed25519 Signed WorldManifest targeting vane.sadaani.com/cas/
    let mut wiz = PublishWizardState::default();
    let signing_key = SigningKey::from_bytes(&[0x42_u8; 32]);
    let (manifest, cas_urls) = wiz
        .execute_full_publish(
            b"fake-client-wasm-blob",
            b"fake-server-wasm-blob",
            &[&wesl],
            &signing_key,
        )
        .expect("4-step Publish Wizard must sign manifest cleanly");
    assert!(manifest.verify().is_ok());
    assert_eq!(cas_urls.len(), 2);
    assert!(
        cas_urls
            .iter()
            .all(|u| u.starts_with(VANE_CAS_UPLOAD_ENDPOINT))
    );
}
