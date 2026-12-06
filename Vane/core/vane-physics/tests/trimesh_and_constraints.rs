//! Verification tests for static triangle-mesh terrain colliders, breakable fixed constraints,
//! and rollback compatibility across constraint detachment.

use glam::{DVec3, Vec3};
use vane_physics::{
    BreakableConstraintSpec, FIXED_PHYSICS_DT, PhysicsRollbackBuffer, VaneBodyKind, VaneCollider,
    VanePhysicsBody, VanePhysicsConfig, VanePhysicsWorld, VaneTransform, VaneVelocity,
};

#[test]
fn static_trimesh_collides_and_cleans_up() {
    let mut world = VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("init oxijolt");

    // 100 m x 100 m terrain patch at y = 0.0 (counter-clockwise upward-facing normal +Y).
    let verts = [
        Vec3::new(-50.0, 0.0, -50.0),
        Vec3::new(-50.0, 0.0, 50.0),
        Vec3::new(50.0, 0.0, 50.0),
        Vec3::new(50.0, 0.0, -50.0),
    ];
    let tris = [[0, 1, 2], [0, 2, 3]];
    world
        .spawn_static_trimesh(1, DVec3::ZERO, &verts, &tris, 0.6, 0.2)
        .expect("spawn static trimesh");

    let ball = VanePhysicsBody::dynamic_sphere(2, 0.5);
    world
        .spawn_body(
            &ball,
            &VaneTransform::from_position(DVec3::new(0.0, 3.0, 0.0)),
            &VaneVelocity::default(),
        )
        .expect("spawn ball");

    for _ in 0..90 {
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("step")
                .is_complete()
        );
    }

    let (pos, _, _) = world.read_kinematics(2).expect("read ball");
    assert!(
        pos.y > 0.35 && pos.y < 0.75,
        "ball should rest on trimesh at y~=0.5, got y={}",
        pos.y
    );

    // Raycast away from the resting ball to hit the trimesh directly.
    let hit = world
        .cast_ray(DVec3::new(10.0, 5.0, 10.0), Vec3::new(0.0, -10.0, 0.0))
        .expect("raycast")
        .expect("trimesh hit");
    assert_eq!(hit.logical_id, Some(1));
    assert!((hit.point.y - 0.0).abs() < 0.02);

    world.remove_body(1).expect("remove trimesh");
    assert!(world.body_id(1).is_none());
}

fn run_shear_and_asymmetric_thrust(world: &mut VanePhysicsWorld) {
    world
        .add_impulse(101, Vec3::new(0.0, 5_000.0, 0.0))
        .expect("shear impulse");
    assert!(
        world
            .step_fixed(FIXED_PHYSICS_DT)
            .expect("step after shear")
            .is_complete()
    );
    let broken = world.poll_broken_constraints().expect("poll break");
    assert_eq!(broken.len(), 1, "wing weld should shear off");
    assert!(!world.is_constraint_enabled(1).expect("disabled check"));

    for _ in 0..20 {
        world
            .add_force_at_position(
                100,
                Vec3::new(0.0, 0.0, -3_000.0),
                DVec3::new(1.2, 0.0, 1.5),
                FIXED_PHYSICS_DT,
            )
            .expect("asymmetric thrust");
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("step detached")
                .is_complete()
        );
    }
}

#[test]
fn breakable_fixed_constraint_holds_then_detaches_and_rolls_back_deterministically() {
    let zero_g = VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 64,
    };
    let mut world = VanePhysicsWorld::new(zero_g).expect("init oxijolt");
    let mut rollback = PhysicsRollbackBuffer::new(64);

    let core_spec = VanePhysicsBody {
        logical_id: 100,
        kind: VaneBodyKind::Dynamic,
        collider: VaneCollider::Box {
            half_extents: Vec3::new(1.0, 0.6, 2.0),
        },
        restitution: 0.2,
        friction: 0.5,
        linear_damping: 0.0,
        angular_damping: 0.0,
        gravity_factor: 0.0,
    };
    let wing_spec = VanePhysicsBody {
        logical_id: 101,
        ..core_spec
    };

    world
        .spawn_body_with_mass(
            &core_spec,
            &VaneTransform::from_position(DVec3::ZERO),
            &VaneVelocity::default(),
            1200.0,
        )
        .expect("spawn core");
    world
        .spawn_body_with_mass(
            &wing_spec,
            &VaneTransform::from_position(DVec3::new(-3.0, 0.0, 0.0)),
            &VaneVelocity::default(),
            250.0,
        )
        .expect("spawn left wing");

    world
        .create_breakable_fixed_constraint(
            1,
            BreakableConstraintSpec {
                logical_id_a: 100,
                logical_id_b: 101,
                break_impulse_linear: 900.0,
                break_impulse_angular: 900.0,
            },
        )
        .expect("create weld");

    // Step gently: weld remains intact (20 N*s/tick on core transfers < 10 N*s to wing).
    for _ in 0..10 {
        world
            .add_force(100, Vec3::new(0.0, 0.0, -1_200.0), FIXED_PHYSICS_DT)
            .expect("gentle thrust");
        assert!(
            world
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("step")
                .is_complete()
        );
        let broken = world.poll_broken_constraints().expect("poll");
        assert!(broken.is_empty(), "gentle thrust must not break weld");
    }
    assert!(world.is_constraint_enabled(1).expect("enabled check"));

    rollback.capture(10, &world);
    run_shear_and_asymmetric_thrust(&mut world);
    let hash_after_break = world.state_hash().expect("hash");

    // Rewind to tick 10 (before the shear) and verify constraint is enabled again!
    rollback.restore(10, &mut world).expect("restore tick 10");
    assert!(
        world.is_constraint_enabled(1).expect("restored enabled"),
        "restoring WorldState must restore constraint enabled state"
    );

    run_shear_and_asymmetric_thrust(&mut world);
    assert_eq!(
        world.state_hash().expect("replayed hash"),
        hash_after_break,
        "constraint break + asymmetric flight replay must be bit-identical"
    );
}
