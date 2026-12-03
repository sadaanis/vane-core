//! Bevy `0.20.1` fixed-timestep (`60 Hz`) ECS bridge for [`VanePhysicsWorld`].

use bevy::prelude::*;
use tracing::error;

use crate::{
    FIXED_PHYSICS_DT, PhysicsRollbackBuffer, VanePhysicsBody, VanePhysicsConfig, VanePhysicsWorld,
    VaneTransform, VaneVelocity,
};

/// Ordered system sets executed inside Bevy's [`FixedUpdate`] schedule.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VanePhysicsSystems {
    /// Registers newly spawned [`VanePhysicsBody`] entities into `oxijolt`.
    SpawnBodies,
    /// Advances `oxijolt` by one deterministic `1/60 s` step.
    StepSimulation,
    /// Writes updated `oxijolt` poses/velocities back into [`VaneTransform`], [`VaneVelocity`],
    /// and Bevy's render [`Transform`].
    SyncBack,
}

/// Bevy plugin registering [`VanePhysicsWorld`], [`PhysicsRollbackBuffer`], and deterministic
/// `60 Hz` [`FixedUpdate`] synchronization systems.
#[derive(Debug, Clone, Copy, Default)]
pub struct VanePhysicsPlugin {
    /// Initial physics configuration.
    pub config: VanePhysicsConfig,
}

impl Plugin for VanePhysicsPlugin {
    fn build(&self, app: &mut App) {
        let world = VanePhysicsWorld::new(self.config)
            .expect("failed to initialize headless oxijolt PhysicsWorld");
        let rollback = PhysicsRollbackBuffer::new(self.config.rollback_history_ticks);

        app.insert_resource(self.config)
            .insert_resource(world)
            .insert_resource(rollback)
            .configure_sets(
                FixedUpdate,
                (
                    VanePhysicsSystems::SpawnBodies,
                    VanePhysicsSystems::StepSimulation,
                    VanePhysicsSystems::SyncBack,
                )
                    .chain(),
            )
            .add_systems(
                FixedUpdate,
                (
                    spawn_unregistered_bodies.in_set(VanePhysicsSystems::SpawnBodies),
                    step_physics_world.in_set(VanePhysicsSystems::StepSimulation),
                    sync_physics_to_ecs.in_set(VanePhysicsSystems::SyncBack),
                ),
            );
    }
}

fn spawn_unregistered_bodies(
    mut physics: ResMut<VanePhysicsWorld>,
    query: Query<(&VanePhysicsBody, &VaneTransform, Option<&VaneVelocity>)>,
) {
    for (body, transform, vel) in &query {
        if physics.body_id(body.logical_id).is_none() {
            let v = vel.copied().unwrap_or_default();
            if let Err(err) = physics.spawn_body(body, transform, &v) {
                error!(
                    logical_id = body.logical_id,
                    error = %err,
                    "failed spawning oxijolt rigid body"
                );
            }
        }
    }
}

fn step_physics_world(mut physics: ResMut<VanePhysicsWorld>, fixed_time: Res<Time<Fixed>>) {
    let dt = if fixed_time.delta_secs() > 0.0 {
        fixed_time.delta_secs()
    } else {
        FIXED_PHYSICS_DT
    };
    if let Err(err) = physics.step_fixed(dt) {
        error!(error = %err, "oxijolt fixed step failed");
    }
}

fn sync_physics_to_ecs(
    physics: Res<VanePhysicsWorld>,
    mut query: Query<(
        &VanePhysicsBody,
        &mut VaneTransform,
        Option<&mut VaneVelocity>,
        Option<&mut Transform>,
    )>,
) {
    let origin = physics.origin_offset();
    for (body, mut vtf, maybe_vel, maybe_render_tf) in &mut query {
        if let Ok((pos, rot, vel)) = physics.read_kinematics(body.logical_id) {
            vtf.position = pos;
            vtf.rotation = rot;
            if let Some(mut vel_comp) = maybe_vel {
                *vel_comp = vel;
            }
            if let Some(mut render_tf) = maybe_render_tf {
                *render_tf = vtf.to_render_transform(origin);
            }
        }
    }
}
