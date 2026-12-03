//! Phase 5 verification tests for native `big_space 0.14` 2 km integer `Grid` + fixed-anchor
//! `oxijolt` (`f64`) multi-bubble physics orchestration and smooth velocity-preserving bubble handoffs.

use bevy::prelude::*;
use glam::{DVec3, Quat, Vec3};
use vane_physics::{
    AuthoritativeBigSpaceRoot, BubbleId, FIXED_PHYSICS_DT, PhysicsBubbleConfig,
    PhysicsBubbleRegistry, VANE_GRID_CELL_EDGE_F64, VaneBigPosition, VaneBigSpacePlugin,
    VaneBodyKind, VaneCellCoord, VaneCollider, VaneFloatingOrigin, VanePhysicsBody, VaneVelocity,
};

#[test]
fn native_big_space_grid_maintains_sub_millimeter_precision_at_5_million_meters() {
    // 1. Authoritative server app: fixed 2 km big_space Grid with NO FloatingOrigin recentering.
    let mut server_app = App::new();
    server_app.add_plugins((
        MinimalPlugins,
        VaneBigSpacePlugin {
            is_server_authoritative: true,
        },
    ));
    let root = server_app
        .world()
        .resource::<AuthoritativeBigSpaceRoot>()
        .root_entity;

    // Spawn a ship and a 0.5 m target at 5,000,000 m (cell x = 2500, cell edge = 2,000 m).
    let ship_cell = VaneCellCoord::new(2500, 0, 0);
    let target_cell = VaneCellCoord::new(2500, 0, 0);
    let ship_entity = server_app
        .world_mut()
        .spawn((
            ChildOf(root),
            ship_cell,
            Transform::from_xyz(12.25, 0.0, 0.0),
        ))
        .id();
    let target_entity = server_app
        .world_mut()
        .spawn((
            ChildOf(root),
            target_cell,
            Transform::from_xyz(32.25, 0.0, 0.0),
        ))
        .id();

    server_app.finish();
    server_app.cleanup();
    server_app.update();

    // Server authoritative Grid cells NEVER drift or get globally recentered.
    assert_eq!(
        *server_app
            .world()
            .entity(ship_entity)
            .get::<VaneCellCoord>()
            .expect("ship cell"),
        VaneCellCoord::new(2500, 0, 0)
    );
    assert_eq!(
        *server_app
            .world()
            .entity(target_entity)
            .get::<VaneCellCoord>()
            .expect("target cell"),
        VaneCellCoord::new(2500, 0, 0)
    );

    // 2. Client app: attaches native big_space::FloatingOrigin to the local camera/ship at 5,000 km.
    let mut client_app = App::new();
    client_app.add_plugins((
        MinimalPlugins,
        VaneBigSpacePlugin {
            is_server_authoritative: false,
        },
    ));
    let client_root = client_app
        .world()
        .resource::<AuthoritativeBigSpaceRoot>()
        .root_entity;

    let client_ship = client_app
        .world_mut()
        .spawn((
            ChildOf(client_root),
            VaneFloatingOrigin,
            VaneCellCoord::new(2500, 0, 0),
            Transform::from_xyz(12.25, 0.0, 0.0),
        ))
        .id();
    let client_target = client_app
        .world_mut()
        .spawn((
            ChildOf(client_root),
            VaneCellCoord::new(2500, 0, 0),
            Transform::from_xyz(32.25, 0.0, 0.0),
        ))
        .id();

    client_app.finish();
    client_app.cleanup();
    client_app.update();

    // GlobalTransform on the client is computed camera-relative by big_space:
    // expected render-space target = (32.25 - 12.25, 0, 0) or cell-relative (32.25, 0, 0) with < 0.1 mm error!
    let target_gt = client_app
        .world()
        .entity(client_target)
        .get::<GlobalTransform>()
        .expect("client target GlobalTransform");
    let ship_gt = client_app
        .world()
        .entity(client_ship)
        .get::<GlobalTransform>()
        .expect("client ship GlobalTransform");
    let render_delta = target_gt.translation() - ship_gt.translation();
    assert!(
        (render_delta - Vec3::new(20.0, 0.0, 0.0)).length() < 1e-4,
        "client camera-relative GlobalTransform at 5,000,000 m must have < 0.1 mm error, got {render_delta:?}"
    );
}

#[test]
fn orbital_fixed_anchor_bubble_crosses_50_cells_without_rebasing_and_hits_half_meter_target() {
    let mut registry = PhysicsBubbleRegistry::new();
    // Anchor orbital bubble permanently at CellCoord(2500, 0, 0) => 5,000,000 m from world origin!
    let orbit_id = registry
        .create_bubble(PhysicsBubbleConfig::orbital(1, [2500, 0, 0], 250_000.0))
        .expect("create orbital bubble");

    // Spawn ship starting at 5,000,000 m moving at +2,000 m/s (+1 cell/sec) for 50 seconds = 100 km (50 cells!).
    let mut ship_spec = VanePhysicsBody::dynamic_sphere(100, 1.0);
    ship_spec.linear_damping = 0.0;
    ship_spec.angular_damping = 0.0;
    ship_spec.gravity_factor = 0.0;

    let start_pos = VaneBigPosition {
        cell: [2500, 0, 0],
        local: DVec3::ZERO,
    };
    registry
        .spawn_entity(
            orbit_id,
            ship_spec,
            start_pos,
            Quat::IDENTITY,
            VaneVelocity {
                linear: Vec3::new(200.0, 0.0, 0.0),
                angular: Vec3::ZERO,
            },
        )
        .expect("spawn orbital ship");

    // Cruise at 400 m/s (within Jolt's default 500 m/s linear velocity limit) for 15,000 ticks
    // (250 seconds => 100 km => 50 consecutive 2 km cells crossed with ZERO oxijolt rebases!).
    registry
        .bubble_mut(orbit_id)
        .expect("orbit bubble")
        .world_mut()
        .set_velocity(
            100,
            VaneVelocity {
                linear: Vec3::new(400.0, 0.0, 0.0),
                angular: Vec3::ZERO,
            },
        )
        .expect("set cruise velocity");

    for _ in 0..15_000 {
        registry
            .step_all(FIXED_PHYSICS_DT)
            .expect("step orbital bubble");
    }

    // Confirm ZERO manual oxijolt rebasing ever happened on the bubble!
    assert_eq!(
        registry
            .bubble(orbit_id)
            .expect("orbit")
            .world()
            .origin_offset(),
        DVec3::ZERO,
        "oxijolt bubble must stay permanently anchored with ZERO per-cell rebasing"
    );

    let (_, ship_pos, _, _) = registry.read_big_pose(100).expect("read ship pose");
    assert!(
        ship_pos.cell[0] >= 2550,
        "ship must have crossed at least 50 consecutive 2 km cells (now at cell {})",
        ship_pos.cell[0]
    );

    // Spawn a tiny 0.5 m target 25.0 m ahead of the ship (now at ~5,100,000 m from world origin!).
    let target_pos = VaneBigPosition {
        cell: ship_pos.cell,
        local: ship_pos.local + DVec3::new(25.0, 0.0, 0.0),
    }
    .normalized(VANE_GRID_CELL_EDGE_F64);
    let target_spec = VanePhysicsBody {
        logical_id: 200,
        kind: VaneBodyKind::Static,
        collider: VaneCollider::Box {
            half_extents: Vec3::splat(0.25), // 0.5 m cube!
        },
        restitution: 0.2,
        friction: 0.5,
        linear_damping: 0.0,
        angular_damping: 0.0,
        gravity_factor: 0.0,
    };
    registry
        .spawn_entity(
            orbit_id,
            target_spec,
            target_pos,
            Quat::IDENTITY,
            VaneVelocity::default(),
        )
        .expect("spawn 0.5m target");

    // Fire a raycast projectile from the ship's nose (+2.0 m ahead) towards the 0.5 m target!
    let muzzle_pos = VaneBigPosition {
        cell: ship_pos.cell,
        local: ship_pos.local + DVec3::new(2.0, 0.0, 0.0),
    }
    .normalized(VANE_GRID_CELL_EDGE_F64);
    let hit = registry
        .cast_ray_in_bubble(orbit_id, &muzzle_pos, Vec3::new(40.0, 0.0, 0.0))
        .expect("cast ray at 5.1 million meters")
        .expect("projectile ray must strike 0.5 m target cleanly");
    assert_eq!(hit.logical_id, Some(200));

    // Distance from muzzle (ship + 2.0 m) to front face of 0.5 m box (ship + 25.0 - 0.25 = +24.75 m) is 22.75 m.
    let expected_dist = 22.75_f32;
    let err_m = (hit.distance - expected_dist).abs();
    assert!(
        err_m < 1e-4,
        "hit precision at 5,100,000 m must be < 0.1 mm (err={err_m} m, dist={})",
        hit.distance
    );
}

#[test]
fn smooth_velocity_preserving_handoff_between_orbital_and_planetary_bubbles() {
    let mut registry = PhysicsBubbleRegistry::new();

    // Bubble 1: Orbital sector anchored at CellCoord(2500, 10, 0) (zero-G).
    let orbit_id = registry
        .create_bubble(PhysicsBubbleConfig::orbital(10, [2500, 10, 0], 50_000.0))
        .expect("create orbit bubble");

    // Bubble 2: Planetary surface patch anchored at CellCoord(2500, 0, 0) (-9.81 m/s^2 gravity).
    let planet_id = registry
        .create_bubble(PhysicsBubbleConfig::planetary_surface(
            20,
            [2500, 0, 0],
            Vec3::new(0.0, -9.81, 0.0),
            20_000.0,
        ))
        .expect("create planet bubble");

    let mut ship = VanePhysicsBody::dynamic_sphere(777, 1.5);
    ship.linear_damping = 0.0;
    ship.angular_damping = 0.0;
    ship.gravity_factor = 0.0;

    let entry_pos = VaneBigPosition {
        cell: [2500, 5, 0], // Right on the orbital-atmosphere interface (10 km above planet anchor)!
        local: DVec3::new(14.75, 120.5, -33.25),
    };
    let entry_vel = VaneVelocity {
        linear: Vec3::new(125.0, -42.5, 18.0),
        angular: Vec3::new(0.15, -0.35, 0.08),
    };
    let entry_rot = Quat::from_euler(EulerRot::YXZ, 0.4, -0.2, 0.1);

    registry
        .spawn_entity(orbit_id, ship, entry_pos, entry_rot, entry_vel)
        .expect("spawn ship in orbit");
    assert_eq!(registry.entity_bubble(777), Some(orbit_id));

    // Step 10 ticks in zero-G orbit: Y velocity must remain constant (-42.5 m/s).
    for _ in 0..10 {
        registry.step_all(FIXED_PHYSICS_DT).expect("step orbit");
    }
    let (_, _, _, pre_handoff_vel) = registry.read_big_pose(777).expect("read pre-handoff");
    assert!((pre_handoff_vel.linear.y - (-42.5)).abs() < 1e-4);

    // Execute smooth velocity-preserving parent bubble handoff (Orbit -> Planet, gravity_factor=1.0)!
    let receipt = registry
        .transfer_entity(777, planet_id, Some(1.0))
        .expect("transfer orbit -> planet");
    assert_eq!(receipt.from_bubble, BubbleId(10));
    assert_eq!(receipt.to_bubble, BubbleId(20));
    assert_eq!(registry.entity_bubble(777), Some(planet_id));

    let pos_err_m = VaneBigPosition::relative_offset_f64(
        &receipt.position_before,
        &receipt.position_after,
        VANE_GRID_CELL_EDGE_F64,
    )
    .length();
    assert!(
        pos_err_m < 1e-6,
        "bubble handoff position continuity error must be < 1 micrometer (got {pos_err_m} m)"
    );
    assert_eq!(
        receipt.velocity_before.linear, receipt.velocity_after.linear,
        "bubble handoff must preserve linear velocity bit-for-bit"
    );
    assert_eq!(
        receipt.velocity_before.angular, receipt.velocity_after.angular,
        "bubble handoff must preserve angular velocity bit-for-bit"
    );

    // Step 60 ticks (1.0 s) inside planetary bubble: gravity (-9.81 m/s^2) now accelerates ship downward!
    for _ in 0..60 {
        registry.step_all(FIXED_PHYSICS_DT).expect("step planet");
    }
    let (_, _, _, post_planet_vel) = registry.read_big_pose(777).expect("read post-planet");
    let expected_vy = -42.5 - 9.81;
    assert!(
        (post_planet_vel.linear.y - expected_vy).abs() < 0.05,
        "planetary bubble gravity must smoothly accelerate ship (expected ~{expected_vy}, got {})",
        post_planet_vel.linear.y
    );
}
