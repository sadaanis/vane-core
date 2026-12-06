//! Phase 11 Hard Exit Gate & Universal Subsystem Verification Suite.
//!
//! Covers:
//! - Exit Gate 11.1: 250 ms Server Hitbox Rewind (clamping >250 ms claims) + Two-Bone/FABRIK IK +
//!   Tnua-`oxijolt` character locomotion
//! - Exit Gate 11.2: <4 ms 16x16x16 `block-mesh-bgm` greedy voxel remesh + incremental `oxijolt`
//!   collider swap + falling sphere cavity drop + navmesh dirty tiles
//! - Retained Flexbox HUD Z-order clamping (`<= 10_000`) & diegetic 3D panel binding
//! - Gerstner ocean heightfield + multi-point `oxijolt` buoyancy settling
//! - Non-rollback camera rigs + 2D scene/rapier2d queueing + full WIT callback dispatch

use std::time::Instant;

use bevy::MinimalPlugins;
use bevy::app::App;
use bevy::asset::AssetPlugin;
use bevy::prelude::*;
use bevy_tnua::prelude::*;
use glam::{DVec3, Quat, Vec3};
use vane_gameplay_kit::{
    BuoyancyRegistry, CombatRewindBuffer, GameplayKitHostCallbacks, HitboxShape, HitboxSnapshot,
    MAX_COMBAT_REWIND_MS, PlatformClient, TnuaOxijoltCharacter, TnuaOxijoltPlugin,
    VaneCharacterScheme, VaneCharacterSchemeConfig, VoxelWorld, WaterSurfaceConfig,
    default_humanoid_tnua_config, solve_fabrik, solve_two_bone_ik, validate_tmx_xml_budget,
};
use vane_physics::{
    FIXED_PHYSICS_DT, VaneBodyKind, VaneCollider, VanePhysicsBody, VanePhysicsConfig,
    VanePhysicsPlugin, VanePhysicsWorld, VaneTransform, VaneVelocity,
};
use vane_protocol::{AssetHash, MAX_GUEST_UI_Z_ORDER};
use vane_wasm_host::{
    GuestHostCallbacks, WitCameraRigMode, WitLocomotionCmd, WitUiFlexDirection, WitUiNodeDesc,
};

#[test]
fn exit_gate_11_1_combat_rewind_200ms_hit_and_250ms_clamp() {
    let mut rewind = CombatRewindBuffer::default();
    let shooter_id = 1_u64;
    let target_id = 2_u64;

    // Target sprints along +X at 10 m/s from t = 0 ms to t = 500 ms (step 20 ms).
    // At t = 300 ms, target is at x = 3.0 m.
    // At t = 500 ms ("now"), target is at x = 5.0 m.
    for tick in 0..=25_u32 {
        let ts_ms = u64::from(tick * 20);
        let x = f64::from(tick * 20) * 0.01;
        rewind.record_snapshot(
            ts_ms,
            [HitboxSnapshot {
                entity_id: target_id,
                position: DVec3::new(x, 1.0, 0.0),
                rotation: Quat::IDENTITY,
                shape: HitboxShape::Capsule {
                    half_height: 0.6,
                    radius: 0.4,
                },
            }],
        );
    }

    // 200 ms RTT client fires down +Z from (3.0, 1.0, -8.0): hits target where it stood at t=300 ms!
    let hit = rewind
        .rewind_raycast(shooter_id, DVec3::new(3.0, 1.0, -8.0), Vec3::Z, 30.0, 200)
        .expect("200 ms lag-compensated shot must hit rewound target at x=3.0");
    assert_eq!(hit.entity_id, target_id);
    assert_eq!(hit.effective_rewind_ms, 200);
    assert!((hit.distance - 7.6).abs() < 0.05);

    // Firing at the CURRENT (t=500 ms) position x=5.0 with 200 ms rewind misses (target was at x=3.0).
    let miss_current =
        rewind.rewind_raycast(shooter_id, DVec3::new(5.0, 1.0, -8.0), Vec3::Z, 30.0, 200);
    assert!(miss_current.is_none());

    // Exploited client claiming 600 ms rewind is strictly clamped to MAX_COMBAT_REWIND_MS (250 ms -> x=2.5).
    // Shooting at x=1.0 (which would match t=100ms if 400ms rewind were trusted) MUST MISS!
    let cheat_miss =
        rewind.rewind_raycast(shooter_id, DVec3::new(1.0, 1.0, -8.0), Vec3::Z, 30.0, 600);
    assert!(cheat_miss.is_none());

    // Shooting at x=2.5 (t=250 ms) succeeds and reports `effective_rewind_ms == 250`.
    let clamped_hit = rewind
        .rewind_raycast(shooter_id, DVec3::new(2.5, 1.0, -8.0), Vec3::Z, 30.0, 600)
        .expect("clamped 250 ms rewind hit");
    assert_eq!(clamped_hit.effective_rewind_ms, MAX_COMBAT_REWIND_MS);
    assert_eq!(clamped_hit.entity_id, target_id);
}

#[test]
fn exit_gate_11_2_voxel_16_cubed_remesh_under_4ms_and_oxijolt_cavity_drop() {
    let mut physics = VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("physics");
    let mut voxels = VoxelWorld::default();

    // Build a solid 16x4x16 voxel slab inside chunk [0, 0, 0].
    voxels.fill_box(1, [0, 0, 0], [16, 4, 16], 1);
    let initial_rebuilt = voxels.remesh_dirty_chunks(&mut physics);
    assert!(initial_rebuilt >= 1);

    // Measure incremental sphere carve + block-mesh-bgm remesh + oxijolt collider swap.
    let start = Instant::now();
    voxels.carve_sphere(1, 8.0, 2.0, 8.0, 3.5);
    let rebuilt = voxels.remesh_dirty_chunks(&mut physics);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;

    assert!(rebuilt >= 1);
    assert!(
        elapsed_ms < 4.0,
        "16^3 voxel remesh + oxijolt collider swap took {elapsed_ms:.3} ms (gate < 4.0 ms)"
    );

    // Dirty navmesh tile recorded for Phase 13 vane-terrain integration.
    let dirty_nav = voxels.drain_dirty_navmesh_tiles();
    assert!(dirty_nav.contains(&(1, [0, 0, 0])));

    // Drop a dynamic sphere directly over the carved hole at (8.0, 8.0, 8.0) -> must fall below y = 0!
    let ball_id = 42_u64;
    physics
        .spawn_body(
            &VanePhysicsBody::dynamic_sphere(ball_id, 0.5),
            &VaneTransform::from_position(DVec3::new(8.0, 8.0, 8.0)),
            &VaneVelocity::default(),
        )
        .expect("spawn dynamic sphere");

    for _ in 0..120 {
        let _ = physics.step_fixed(FIXED_PHYSICS_DT).expect("step physics");
    }
    let (final_pos, _, _) = physics.read_kinematics(ball_id).expect("read ball pose");
    assert!(
        final_pos.y < 0.0,
        "sphere should have fallen cleanly through carved voxel crater, got y = {}",
        final_pos.y
    );

    // Drop a second sphere over intact solid voxel slab at (2.0, 8.0, 2.0) -> must come to rest on y = 4.0!
    let solid_ball_id = 43_u64;
    physics
        .spawn_body(
            &VanePhysicsBody::dynamic_sphere(solid_ball_id, 0.5),
            &VaneTransform::from_position(DVec3::new(2.0, 8.0, 2.0)),
            &VaneVelocity::default(),
        )
        .expect("spawn solid ball");

    for _ in 0..120 {
        let _ = physics.step_fixed(FIXED_PHYSICS_DT).expect("step physics");
    }
    let (solid_pos, _, _) = physics
        .read_kinematics(solid_ball_id)
        .expect("read solid ball");
    assert!(
        solid_pos.y > 4.2 && solid_pos.y < 4.7,
        "sphere over intact voxel slab must rest on top surface y~=4.5, got y = {}",
        solid_pos.y
    );
}

#[test]
fn ui_z_order_clamping_diegetic_panels_and_wit_dispatch() {
    let physics = VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("physics");
    let mut cb = GameplayKitHostCallbacks::new(physics, PlatformClient::default());

    // Guest attempts an extreme malicious z_order above MAX_GUEST_UI_Z_ORDER.
    cb.ui_upsert_hud_node(WitUiNodeDesc {
        node_id: 1,
        parent_id: None,
        direction: WitUiFlexDirection::Column,
        size: [320.0, 120.0],
        z_order: 9_999_999,
        text: Some("VANTAGE HUD".to_owned()),
        rgba_hex: 0x0B0F_14FF,
    })
    .expect("upsert root hud");

    let root = cb.ui.get_node(1).expect("root node exists");
    assert_eq!(root.z_order, MAX_GUEST_UI_Z_ORDER);

    cb.ui_upsert_hud_node(WitUiNodeDesc {
        node_id: 2,
        parent_id: Some(1),
        direction: WitUiFlexDirection::Row,
        size: [100.0, 32.0],
        z_order: -50_000,
        text: None,
        rgba_hex: 0x14B8_A6FF,
    })
    .expect("upsert child");
    assert_eq!(
        cb.ui.get_node(2).expect("child").z_order,
        -MAX_GUEST_UI_Z_ORDER
    );

    cb.ui_attach_diegetic_panel(77, 1, 1.2, 0.8);
    assert_eq!(cb.diegetic_ui.len(), 1);

    // Removing root prunes child subtree.
    cb.ui_remove_node(1);
    assert_eq!(cb.ui.node_count(), 0);

    // 2D + Camera + IK dispatch through GuestHostCallbacks
    let sprite_id = cb.scene2d_spawn_sprite(
        AssetHash::from_bytes([1_u8; 32]),
        None,
        [10.0, 20.0],
        [32.0, 32.0],
        2.0,
    );
    cb.scene2d_apply_impulse(sprite_id, [5.0, -3.0]);
    assert_eq!(cb.scene_2d.pending_impulses.len(), 1);

    cb.camera_set_rig(
        WitCameraRigMode::Cockpit6Dof,
        77,
        [0.0, 0.5, -1.5],
        90.0,
        0.25,
    );
    cb.camera_add_shake(0.5, 0.4);
    cb.camera.step(0.05);
    let (_, _, fov) = cb.camera.evaluate_pose(Vec3::ZERO, Quat::IDENTITY);
    assert!(fov > 75.0 && fov <= 90.0);

    cb.character_set_ik_target(77, 3, [1.2, 1.5, 0.4], 0.8);
    assert_eq!(cb.ik_targets.get_target(77, 3).expect("ik").weight, 0.8);
}

#[test]
fn deterministic_two_bone_and_fabrik_ik_converge() {
    let root = Vec3::ZERO;
    let mid = Vec3::new(0.0, 1.0, 0.0);
    let end = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(1.1, 1.1, 0.0);
    let pole = Vec3::new(0.0, 1.0, 1.0);

    let (solved_mid, solved_end) = solve_two_bone_ik(root, mid, end, target, pole, 1.0);
    assert!(
        (solved_end - target).length() < 1e-3,
        "two-bone IK error too high: {}",
        (solved_end - target).length()
    );
    assert!(((solved_mid - root).length() - 1.0).abs() < 1e-3);
    assert!(((solved_end - solved_mid).length() - 1.0).abs() < 1e-3);

    let chain = [
        Vec3::ZERO,
        Vec3::new(0.0, 0.5, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 1.5, 0.0),
    ];
    let fabrik_target = Vec3::new(0.9, 0.8, 0.3);
    let out = solve_fabrik(&chain, fabrik_target, 16, 1e-4, 1.0);
    assert!((out[3] - fabrik_target).length() < 1e-3);
    for pair in out.windows(2) {
        assert!(((pair[1] - pair[0]).length() - 0.5).abs() < 1e-3);
    }
}

#[test]
fn tnua_oxijolt_character_walks_over_static_floor() {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin::default(),
        VanePhysicsPlugin {
            config: VanePhysicsConfig::default(),
        },
        TnuaOxijoltPlugin::new(Update),
    ));

    // Spawn static floor + dynamic character capsule inside VanePhysicsWorld.
    let floor_id = 100_u64;
    let char_id = 200_u64;
    {
        let mut physics = app.world_mut().resource_mut::<VanePhysicsWorld>();
        physics
            .spawn_body(
                &VanePhysicsBody::static_box(floor_id, Vec3::new(50.0, 1.0, 50.0)),
                &VaneTransform::from_position(DVec3::new(0.0, -1.0, 0.0)),
                &VaneVelocity::default(),
            )
            .expect("spawn floor");
        physics
            .spawn_body_with_mass(
                &VanePhysicsBody {
                    logical_id: char_id,
                    kind: VaneBodyKind::Dynamic,
                    collider: VaneCollider::Capsule {
                        half_height: 0.4,
                        radius: 0.35,
                    },
                    restitution: 0.0,
                    friction: 0.2,
                    linear_damping: 0.0,
                    angular_damping: 0.5,
                    gravity_factor: 1.0,
                },
                &VaneTransform::from_position(DVec3::new(0.0, 1.1, 0.0)),
                &VaneVelocity::default(),
                75.0,
            )
            .expect("spawn char");
    }

    let cfg_handle = {
        let mut assets = app
            .world_mut()
            .resource_mut::<Assets<VaneCharacterSchemeConfig>>();
        assets.add(default_humanoid_tnua_config(1.1))
    };

    app.world_mut().spawn((
        TnuaOxijoltCharacter {
            logical_id: char_id,
        },
        TnuaController::<VaneCharacterScheme>::default(),
        TnuaConfig::<VaneCharacterScheme>(cfg_handle),
    ));

    app.world_mut()
        .resource_mut::<vane_gameplay_kit::CharacterLocomotionQueue>()
        .set_locomotion(
            char_id,
            WitLocomotionCmd {
                desired_velocity: [1.0, 0.0, 0.0],
                desired_forward: [1.0, 0.0, 0.0],
                jump: false,
                crouch: false,
            },
        );

    app.finish();
    app.cleanup();

    // Advance 30 update cycles + physics fixed steps.
    for _ in 0..30 {
        app.update();
        let _ = app
            .world_mut()
            .resource_mut::<VanePhysicsWorld>()
            .step_fixed(FIXED_PHYSICS_DT)
            .expect("step");
    }

    let (pos, _, vel) = app
        .world()
        .resource::<VanePhysicsWorld>()
        .read_kinematics(char_id)
        .expect("read char kinematics");
    assert!(
        pos.x > 0.2 || vel.linear.x > 0.5,
        "tnua+oxijolt character must accelerate forward along +X: pos={pos}, vel={:?}",
        vel.linear
    );
    assert!(
        pos.y > 0.3,
        "character should float/stand above floor y=0, got {}",
        pos.y
    );
}

#[test]
fn water_gerstner_and_oxijolt_buoyancy_float_hull() {
    let surface = WaterSurfaceConfig::default();
    let (h0, n0) = surface.sample_surface(0.0, 0.0, 0.0);
    assert!(h0.is_finite());
    assert!((n0.length() - 1.0).abs() < 1e-4);

    let mut physics = VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("physics");
    let boat_id = 301_u64;
    physics
        .spawn_body_with_mass(
            &VanePhysicsBody {
                logical_id: boat_id,
                kind: VaneBodyKind::Dynamic,
                collider: VaneCollider::Box {
                    half_extents: Vec3::new(1.0, 0.5, 2.0),
                },
                restitution: 0.1,
                friction: 0.3,
                linear_damping: 0.2,
                angular_damping: 0.4,
                gravity_factor: 1.0,
            },
            &VaneTransform::from_position(DVec3::new(0.0, -0.8, 0.0)),
            &VaneVelocity::default(),
            450.0,
        )
        .expect("spawn hull");

    let mut buoyancy = BuoyancyRegistry::default();
    buoyancy.set_buoyancy_profile(boat_id, 450.0, 2.0, 2.5);

    for step in 0..180_u16 {
        let t = f32::from(step) * FIXED_PHYSICS_DT;
        buoyancy.step_buoyancy(&mut physics, &surface, t, FIXED_PHYSICS_DT);
        let _ = physics.step_fixed(FIXED_PHYSICS_DT).expect("step");
    }

    let (final_pos, _, _) = physics.read_kinematics(boat_id).expect("read boat");
    assert!(
        final_pos.y > -0.6 && final_pos.y < 1.2,
        "buoyant hull (450 kg/m^3) should rise to float near water surface y~0, got y={}",
        final_pos.y
    );
}

#[test]
fn tmx_xml_budget_rejects_adversarial_attribute_flood_and_accepts_valid_tmx() {
    let valid_tmx = br#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="16" height="16" tilewidth="32" tileheight="32">
  <layer id="1" name="Ground" width="16" height="16"/>
</map>"#;
    validate_tmx_xml_budget(valid_tmx).expect("valid tmx map should pass budget check");

    let mut evil = String::from("<map ");
    for idx in 0..500_usize {
        use std::fmt::Write as _;
        let _ = write!(evil, "a{idx}=\"{idx}\" ");
    }
    evil.push_str("/>");

    let start = Instant::now();
    let err = validate_tmx_xml_budget(evil.as_bytes())
        .expect_err("500-attribute start tag must be rejected before tiled parser");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    assert!(err.contains("attributes limit"), "unexpected error: {err}");
    assert!(elapsed_ms < 5.0, "O(N) guard took {elapsed_ms:.3} ms");
}
