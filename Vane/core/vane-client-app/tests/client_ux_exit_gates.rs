//! Phase 9 Hard Verification Exit Gates (9.2 & 9.3) for Vane Client UX Shell, Isolated
//! Top-Camera Escape Drawer, Guest Z-Order Ceiling, `vane://` Deep Links, and GPU TDR Quarantine.

use std::time::Instant;

use bevy::prelude::*;
use vane_client_app::{
    ClientShellMode, ClientShellState, EscapeDrawerState, GuestInputGate, GuestUiLayerRegistry,
    HOST_OVERLAY_Z_BASE, HOST_TOP_CAMERA_ORDER, HostOverlayCamera, JoinOverlayState, JoinStage,
    QuarantineModalState, VaneClientUiPlugin, VaneDeepLink, parse_client_cli_args,
};
use vane_protocol::{
    AssetHash, CommandBufferDecoder, CommandBufferEncoder, CommandRecord, MAX_GUEST_UI_Z_ORDER,
};
use vane_shader_guard::{DeviceLostEvent, DeviceLostTrap, ShaderQuarantineStore};

#[test]
fn exit_gate_9_2_cold_boot_to_interactive_main_menu_under_800ms() {
    let start = Instant::now();

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        VaneClientUiPlugin {
            headless: true,
            startup_deep_link: None,
        },
    ));
    app.finish();
    app.cleanup();
    app.update();

    let wall_ms = start.elapsed().as_millis();
    let shell = app.world().resource::<ClientShellState>();
    assert!(
        shell.main_menu_interactive,
        "Main Menu must be interactive after first frame"
    );
    assert_eq!(shell.mode, ClientShellMode::MainMenu);
    let reported_ms = shell.cold_boot_ready_ms.expect("cold boot metric recorded");
    assert!(
        wall_ms < 800 && u128::from(reported_ms) < 800,
        "cold boot to interactive Main Menu exceeded 800 ms budget: wall={wall_ms}ms reported={reported_ms}ms"
    );
}

#[test]
fn exit_gate_9_3_guest_ui_z_order_clamped_and_escape_hijack_blocked() {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        VaneClientUiPlugin {
            headless: true,
            startup_deep_link: None,
        },
    ));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.finish();
    app.cleanup();
    app.update();

    // 1. Verify isolated top-order host overlay camera exists at order == HOST_TOP_CAMERA_ORDER.
    let mut cam_query = app.world_mut().query::<&HostOverlayCamera>();
    let cameras: Vec<isize> = cam_query
        .iter(app.world())
        .map(|c| c.render_order)
        .collect();
    assert_eq!(cameras, vec![HOST_TOP_CAMERA_ORDER]);

    // 2. Untrusted guest attempts to set UI Z-order above host ceiling via BOTH command buffer
    //    and direct registry call.
    let mut enc = CommandBufferEncoder::with_capacity(32);
    enc.push_ui_z_order(77, i32::MAX);
    let decoded = CommandBufferDecoder::decode_all(&enc.finish()).expect("decode cmd buffer");
    let mut registry = app.world_mut().resource_mut::<GuestUiLayerRegistry>();
    for rec in decoded {
        if let CommandRecord::SetUiZOrder {
            node_id,
            clamped_z_order,
        } = rec
        {
            let enforced = registry.set_guest_z_order(node_id, clamped_z_order);
            assert!(enforced <= MAX_GUEST_UI_Z_ORDER);
            assert!(enforced < HOST_OVERLAY_Z_BASE);
        }
    }
    let hostile_z = registry.set_guest_z_order(88, HOST_OVERLAY_Z_BASE + 50_000);
    assert_eq!(hostile_z, MAX_GUEST_UI_Z_ORDER);
    assert!(registry.max_guest_z() < HOST_OVERLAY_Z_BASE);
    assert!(registry.clamped_attempts >= 1);

    // 3. Untrusted guest attempts to bind/hijack KeyCode::Escape -> strictly blocked!
    {
        let mut gate = app.world_mut().resource_mut::<GuestInputGate>();
        assert!(
            !gate.try_register_guest_binding(KeyCode::Escape),
            "guest Wasm must never be permitted to bind KeyCode::Escape"
        );
        assert!(gate.try_register_guest_binding(KeyCode::KeyW));
        assert_eq!(gate.blocked_guest_escape_hijacks, 1);
    }

    // 4. Press KeyCode::Escape + KeyCode::Space in active match: host PreUpdate MUST intercept Esc,
    //    open EscapeDrawerState, and prevent guest input gate from receiving Escape.
    app.world_mut().resource_mut::<ClientShellState>().mode = ClientShellMode::InMatch;
    {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.press(KeyCode::Escape);
        keys.press(KeyCode::Space);
    }
    app.update();

    let drawer = app.world().resource::<EscapeDrawerState>();
    let gate = app.world().resource::<GuestInputGate>();
    assert!(
        drawer.open,
        "Host Escape Drawer must open when Esc is pressed"
    );
    assert_eq!(drawer.escape_interceptions, 1);
    assert!(gate.escape_intercepted_this_frame);
    assert!(
        !gate.guest_forwarded_keys.contains(&KeyCode::Escape),
        "KeyCode::Escape must never leak to guest Wasm"
    );
    assert!(
        gate.guest_forwarded_keys.is_empty(),
        "gameplay keys must be suppressed while host Escape drawer is open"
    );
}

#[test]
fn deep_link_cli_and_device_lost_quarantine_transition() {
    let args = vec![
        "vane-client-linux".to_owned(),
        "--headless".to_owned(),
        "vane://join/voidbreaker-eu-west-01".to_owned(),
    ];
    let cfg = parse_client_cli_args(&args);
    assert_eq!(
        cfg.startup_deep_link,
        Some(VaneDeepLink::Join {
            endpoint_id: "voidbreaker-eu-west-01".to_owned(),
            relay_url: None,
            world_hash: None,
        })
    );

    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        VaneClientUiPlugin {
            headless: true,
            startup_deep_link: cfg.startup_deep_link,
        },
    ));
    app.finish();
    app.cleanup();
    app.update();

    // Join overlay started automatically at Stage 1 from CLI deep link.
    {
        let join = app.world().resource::<JoinOverlayState>();
        assert!(join.is_active());
        assert_eq!(join.stage, Some(JoinStage::QuicAndBiscuit));
    }

    // Enter match and trigger synthetic wgpu::DeviceLost -> exits match, persists hash in redb,
    // and opens Quarantine Modal.
    let tmp = tempfile::tempdir().expect("tempdir");
    let db_path = tmp.path().join("client_quarantine.redb");
    let store = ShaderQuarantineStore::open(&db_path).expect("open redb");
    let trap = DeviceLostTrap::new(store);
    let offending = AssetHash::hash_bytes(b"faulty_creator_shader");

    app.world_mut().resource_mut::<ClientShellState>().mode = ClientShellMode::InMatch;
    let mut shell = app.world_mut().resource_mut::<ClientShellState>().clone();
    let mut join = app.world_mut().resource_mut::<JoinOverlayState>().clone();
    let mut modal = app
        .world_mut()
        .resource_mut::<QuarantineModalState>()
        .clone();

    shell
        .trigger_device_lost_recovery(
            &trap,
            &DeviceLostEvent {
                offending_shader: offending,
                world_id: Some("voidbreaker-eu-west-01".to_owned()),
                driver_message: "DXGI_ERROR_DEVICE_HUNG".to_owned(),
            },
            &mut join,
            &mut modal,
        )
        .expect("handle device lost");

    assert_eq!(shell.mode, ClientShellMode::MainMenu);
    assert!(!join.is_active());
    assert!(modal.is_open());
    assert!(
        trap.store()
            .is_quarantined(offending)
            .expect("quarantine check")
    );
}
