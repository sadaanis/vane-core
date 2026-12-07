//! Phase 13 exit gate tests for `vane-terrain`.
#![allow(clippy::float_cmp)]

use glam::{DVec3, Vec2, Vec3};
use vane_physics::{VanePhysicsConfig, VanePhysicsWorld};
use vane_terrain::{
    ActiveRagdollHandoff, ActiveRagdollMode, DynamicObstacleCarver, FoliageBender,
    FoliageScatterConfig, Keyframe, KeyframeTrack, NavmeshTileRegistry, SplineCarveKind,
    TERRAIN_SPLAT_LAYERS, TerrainCell128, TerrainSplatCell, TerrainSpline, TerrainStamp,
    TerrainStampKind, apply_hydraulic_erosion, apply_stamp, apply_thermal_erosion,
    create_atmospheric_entry_plasma_effect, evaluate_height_blend, parse_vane_gltf_extras,
    scatter_foliage_on_cell, validate_terrain_shaders,
};

#[test]
fn exit_gate_13_1_terrain_shaders_pass_guard() {
    validate_terrain_shaders().expect("all vane-terrain WGSL shaders must pass vane-shader-guard");
}

#[test]
fn exit_gate_13_2_hole_mask_exposes_cave_collider_opening_in_oxijolt() {
    let mut cell = TerrainCell128::new_flat([0, 0], 17, 10.0);
    let mut phys =
        VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("oxijolt world initializes");
    let cell_body_id = 101_u64;

    // Solid terrain initially blocks downward ray at cell center (64, 50, 64).
    cell.sync_to_oxijolt(cell_body_id, &mut phys)
        .expect("initial oxijolt terrain sync succeeds");
    let _ = phys.step_fixed(1.0 / 60.0).expect("physics step succeeds");
    let hit_before = phys
        .cast_ray(DVec3::new(64.0, 50.0, 64.0), Vec3::NEG_Y * 100.0)
        .expect("raycast succeeds");
    assert!(
        hit_before.is_some(),
        "solid 128 m terrain cell must block downward ray before hole cut"
    );

    // Cut 12 m cave opening at (64, 64) and resync collider.
    cell.set_hole_circle(64.0, 64.0, 12.0, true);
    cell.sync_to_oxijolt(cell_body_id, &mut phys)
        .expect("hole-masked oxijolt terrain sync succeeds");
    let _ = phys.step_fixed(1.0 / 60.0).expect("physics step succeeds");

    let hit_after = phys
        .cast_ray(DVec3::new(64.0, 50.0, 64.0), Vec3::NEG_Y * 100.0)
        .expect("raycast succeeds");
    assert!(
        hit_after.is_none(),
        "ray dropped through hole_mask opening must not collide with excluded quads"
    );

    // Adjacent unmasked quad at (16, 16) still collides accurately at y=10 m.
    let hit_edge = phys
        .cast_ray(DVec3::new(16.0, 50.0, 16.0), Vec3::NEG_Y * 100.0)
        .expect("raycast succeeds")
        .expect("solid edge must remain physical");
    assert!((hit_edge.point.y - 10.0).abs() < 0.25);
}

#[test]
fn exit_gate_13_3_splat_brushes_erosion_splines_and_foliage() {
    let mut cell = TerrainCell128::new_flat([0, 0], 33, 5.0);
    apply_stamp(
        &mut cell,
        &TerrainStamp {
            kind: TerrainStampKind::Raise,
            center_xz: Vec2::new(64.0, 64.0),
            radius_m: 28.0,
            strength: 12.0,
        },
    );
    let peak_before_erosion = cell.sample_height(64.0, 64.0);
    assert!(peak_before_erosion > 14.0);

    apply_thermal_erosion(&mut cell, 0.3, 4);
    apply_hydraulic_erosion(&mut cell, 200, 42);
    assert!(cell.sample_height(64.0, 64.0) < peak_before_erosion);

    // Carve river spline across cell.
    let spline = TerrainSpline {
        control_points: vec![
            Vec3::new(8.0, 3.0, 20.0),
            Vec3::new(40.0, 2.5, 48.0),
            Vec3::new(88.0, 2.0, 80.0),
            Vec3::new(120.0, 1.5, 108.0),
        ],
        half_width_m: 8.0,
        shoulder_m: 4.0,
        kind: SplineCarveKind::River { channel_depth_m: 3 },
    };
    let h_pre_river = cell.sample_height(88.0, 80.0);
    spline.carve_into_cell(&mut cell, None, 2);
    assert!(cell.sample_height(88.0, 80.0) < h_pre_river);

    // 8-layer height-blended splatmap normalization.
    let mut weights = [0.0_f32; TERRAIN_SPLAT_LAYERS];
    weights[0] = 0.55;
    weights[3] = 0.45;
    let heights = [0.15, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.0];
    let blended = evaluate_height_blend(weights, heights, 0.2);
    let sum: f32 = blended.iter().sum();
    assert!((sum - 1.0).abs() < 1e-4);
    assert!(blended[3] > blended[0]);

    let mut splat = TerrainSplatCell::new(cell.grid_res, 0);
    splat.paint_brush(64.0, 64.0, 3, 20.0, 1.0);

    // Deterministic grass/foliage scatter with benders & horizon impostor flagging.
    let instances = scatter_foliage_on_cell(
        &cell,
        &FoliageScatterConfig::default(),
        Vec3::new(0.0, 12.0, 0.0),
        1.0,
        &[FoliageBender {
            position: Vec3::new(20.0, 5.0, 20.0),
            radius_m: 6.0,
            strength: 1.0,
        }],
        42,
    );
    assert_ne!(instances.len(), 0);
    assert!(instances.iter().any(|i| i.use_impostor));
}

#[test]
fn exit_gate_13_4_hanabi_sequencer_ragdoll_navmesh_and_skein_bridge() {
    // Hanabi HDR atmospheric entry plasma asset builds cleanly.
    let effect = create_atmospheric_entry_plasma_effect();
    assert_eq!(effect.name, "vane_atmospheric_entry_plasma");

    // KeyframeTrack backed by bevy::curve::UnevenSampleAutoCurve.
    let track = KeyframeTrack {
        name: "camera.fov_deg".to_owned(),
        keyframes: vec![
            Keyframe {
                time_sec: 0.0,
                value: 60.0,
            },
            Keyframe {
                time_sec: 1.0,
                value: 90.0,
            },
            Keyframe {
                time_sec: 2.0,
                value: 75.0,
            },
        ],
    };
    let mid = track.sample(0.5).expect("keyframe curve sample succeeds");
    assert!(mid > 65.0 && mid < 85.0);

    // Active-ragdoll hit-reaction -> FullRagdoll -> HybridMotorBlend -> KinematicDriven.
    let mut ragdoll = ActiveRagdollHandoff::default();
    ragdoll.apply_impact_impulse(80.0, 0.5);
    assert_eq!(ragdoll.mode, ActiveRagdollMode::FullRagdoll);
    assert_eq!(ragdoll.motor_blend, 0.0);
    ragdoll.step_recovery(0.6);
    assert_eq!(ragdoll.mode, ActiveRagdollMode::HybridMotorBlend);
    ragdoll.step_recovery(1.0);
    assert_eq!(ragdoll.mode, ActiveRagdollMode::KinematicDriven);
    assert_eq!(ragdoll.motor_blend, 1.0);

    // Dynamic obstacle carver dirties Recast navmesh tiles & rebuild flush records them.
    let mut nav = NavmeshTileRegistry::with_tile_edge(32.0);
    nav.mark_obstacle_dirty(&DynamicObstacleCarver {
        entity_id: 99,
        center: Vec3::new(31.5, 0.0, 31.5),
        half_extents: Vec3::new(3.0, 2.0, 3.0),
    });
    assert!(nav.dirty_tiles.contains(&[0, 0]));
    assert!(nav.dirty_tiles.contains(&[1, 1]));
    let rebuilt = nav.flush_rebuilt_tiles();
    assert!(rebuilt.len() >= 4);
    assert!(nav.dirty_tiles.is_empty());

    // Blender glTF extras -> BEVY_skein round-trip.
    let extras = r#"{"BEVY_skein": [{"vane::SpawnPoint": {"team": 1, "radius": 4.5}}]}"#;
    let parsed = parse_vane_gltf_extras(extras).expect("valid BEVY_skein glTF extras");
    assert!(parsed.components.contains_key("vane::SpawnPoint"));
}
