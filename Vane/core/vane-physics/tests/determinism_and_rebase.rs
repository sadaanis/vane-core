//! Deterministic `oxijolt` rollback, raycast/overlap query, and floating-origin rebasing tests.

use glam::{DVec3, Vec3};
use vane_physics::{
    FIXED_PHYSICS_DT, PhysicsRollbackBuffer, VanePhysicsBody, VanePhysicsConfig, VanePhysicsWorld,
    VaneTransform, VaneVelocity,
};

#[test]
fn oxijolt_rollback_is_bit_identical_after_60_ticks() {
    let mut world = VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("init oxijolt");
    let mut rollback = PhysicsRollbackBuffer::new(128);

    // Static floor at y = -1.0 (top surface at y = 0.0).
    let floor = VanePhysicsBody::static_box(1, Vec3::new(50.0, 1.0, 50.0));
    world
        .spawn_body(
            &floor,
            &VaneTransform::from_position(DVec3::new(0.0, -1.0, 0.0)),
            &VaneVelocity::default(),
        )
        .expect("spawn floor");

    // Two dynamic spheres that bounce and collide.
    let ball_a = VanePhysicsBody::dynamic_sphere(10, 0.5);
    let ball_b = VanePhysicsBody::dynamic_sphere(11, 0.5);
    world
        .spawn_body(
            &ball_a,
            &VaneTransform::from_position(DVec3::new(-1.0, 3.0, 0.0)),
            &VaneVelocity {
                linear: Vec3::new(3.5, 0.0, 0.0),
                angular: Vec3::ZERO,
            },
        )
        .expect("spawn ball A");
    world
        .spawn_body(
            &ball_b,
            &VaneTransform::from_position(DVec3::new(1.0, 3.0, 0.0)),
            &VaneVelocity {
                linear: Vec3::new(-3.5, 0.0, 0.0),
                angular: Vec3::ZERO,
            },
        )
        .expect("spawn ball B");

    // Step 15 warmup ticks, capture snapshot at tick 15.
    for _ in 0..15 {
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("warmup step")
                .is_complete()
        );
    }
    rollback.capture(15, &world);

    // Simulate ticks 16..=75 with an impulse at tick 30.
    for tick in 16..=75 {
        if tick == 30 {
            world
                .add_impulse(10, Vec3::new(0.0, 6.0, 2.0))
                .expect("impulse");
        }
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("step")
                .is_complete()
        );
    }
    let first_hash = world.state_hash().expect("hash 1");
    let first_a = world.read_kinematics(10).expect("read ball A");

    // Now corrupt future state with a completely bogus impulse, then roll back to tick 15!
    world
        .add_impulse(10, Vec3::new(50.0, -20.0, 10.0))
        .expect("corrupt impulse");
    assert!(
        world
            .step_fixed(FIXED_PHYSICS_DT)
            .expect("corrupt step")
            .is_complete()
    );
    assert_ne!(
        world.state_hash().expect("corrupt hash"),
        first_hash,
        "sanity check: state diverged before rollback"
    );

    rollback.restore(15, &mut world).expect("restore tick 15");

    // Re-simulate ticks 16..=75 with identical inputs -> MUST be bit-identical!
    for tick in 16..=75 {
        if tick == 30 {
            world
                .add_impulse(10, Vec3::new(0.0, 6.0, 2.0))
                .expect("replay impulse");
        }
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("replay step")
                .is_complete()
        );
    }
    let replay_hash = world.state_hash().expect("hash 2");
    let replay_a = world.read_kinematics(10).expect("read replay ball A");

    assert_eq!(
        replay_hash, first_hash,
        "oxijolt rollback replay must be 100% bit-identical"
    );
    assert_eq!(replay_a.0, first_a.0);
    assert_eq!(replay_a.1, first_a.1);
}

#[test]
fn raycast_overlap_and_floating_origin_rebase_preserve_global_precision() {
    let mut world = VanePhysicsWorld::new(VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 32,
    })
    .expect("init zero-g oxijolt");

    let target = VanePhysicsBody::static_box(42, Vec3::splat(1.0));
    let target_pos = DVec3::new(2010.0, 5.0, -4000.0);
    world
        .spawn_body(
            &target,
            &VaneTransform::from_position(target_pos),
            &VaneVelocity::default(),
        )
        .expect("spawn target");

    // Rebase sector by (+2000, 0, -4000) so local Jolt coordinates shrink to (10, 5, 0)!
    let rebase = world
        .rebase_sector(DVec3::new(2000.0, 0.0, -4000.0))
        .expect("rebase sector");
    assert_eq!(rebase.body_count, 1);
    assert_eq!(rebase.new_origin_offset, DVec3::new(2000.0, 0.0, -4000.0));

    let (global_pos, _, _) = world.read_kinematics(42).expect("read rebased target");
    assert!(
        (global_pos - target_pos).length() < 1e-6,
        "global double-precision position must be preserved across rebase: {global_pos:?}"
    );

    // Raycast in global coordinates strikes logical entity 42 cleanly after rebase.
    let hit = world
        .cast_ray(DVec3::new(2000.0, 5.0, -4000.0), Vec3::new(20.0, 0.0, 0.0))
        .expect("cast ray")
        .expect("ray must strike rebased box");
    assert_eq!(hit.logical_id, Some(42));
    assert!((hit.distance - 9.0).abs() < 1e-3);

    // Sphere overlap in global coordinates finds logical entity 42.
    let overlaps = world
        .overlap_sphere(DVec3::new(2010.0, 5.0, -4000.0), 0.5)
        .expect("overlap sphere");
    assert_eq!(overlaps.len(), 1);
    assert_eq!(overlaps[0].logical_id, Some(42));
}
