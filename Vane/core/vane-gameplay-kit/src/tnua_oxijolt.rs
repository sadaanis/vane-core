//! `bevy-tnua 0.33.2` (`f64`) physics integration backend for `oxijolt` (`vane-physics`).
//!
//! Connects [`TnuaController`] and [`TnuaMotor`] cleanly into [`VanePhysicsWorld`] using
//! double-precision kinematics and ignored-body floor raycasts.

use std::collections::BTreeMap;

use bevy::ecs::schedule::{InternedScheduleLabel, ScheduleLabel};
use bevy::math::DVec3 as BevyDVec3;
use bevy::prelude::*;
use bevy_tnua::builtins::{
    TnuaBuiltinCrouch, TnuaBuiltinCrouchConfig, TnuaBuiltinJump, TnuaBuiltinJumpConfig,
    TnuaBuiltinWalk, TnuaBuiltinWalkConfig,
};
use bevy_tnua::prelude::*;
use bevy_tnua_physics_integration_layer::TnuaPipelineSystems;
use bevy_tnua_physics_integration_layer::data_for_backends::{
    TnuaGravity, TnuaMotor, TnuaProximitySensor, TnuaProximitySensorOutput, TnuaRigidBodyTracker,
    TnuaToggle,
};
use bevy_tnua_physics_integration_layer::math::{AdjustPrecision, AsF32, Vector3};
use vane_physics::{VanePhysicsWorld, VaneVelocity};
use vane_wasm_host::WitLocomotionCmd;

#[allow(missing_docs)]
mod scheme {
    use bevy_tnua::builtins::{TnuaBuiltinCrouch, TnuaBuiltinJump, TnuaBuiltinWalk};
    use bevy_tnua::prelude::*;

    /// Standard Project Vane Tnua character control scheme (`Walk` basis + `Jump` + `Crouch`).
    #[derive(TnuaScheme)]
    #[scheme(basis = TnuaBuiltinWalk)]
    pub enum VaneCharacterScheme {
        /// Standard variable-height jump action.
        Jump(TnuaBuiltinJump),
        /// Standard crouch offset action.
        Crouch(TnuaBuiltinCrouch),
    }
}

pub use scheme::{VaneCharacterScheme, VaneCharacterSchemeConfig};

/// Creates a balanced humanoid [`VaneCharacterSchemeConfig`] matching typical `1.8 m` capsules.
pub fn default_humanoid_tnua_config(float_height: f64) -> VaneCharacterSchemeConfig {
    VaneCharacterSchemeConfig {
        basis: TnuaBuiltinWalkConfig {
            float_height,
            speed: 7.5,
            ..Default::default()
        },
        jump: TnuaBuiltinJumpConfig {
            height: 2.2,
            ..Default::default()
        },
        crouch: TnuaBuiltinCrouchConfig {
            float_offset: -0.45,
            ..Default::default()
        },
    }
}

/// Component binding an ECS character entity to a deterministic `logical_id` inside
/// [`VanePhysicsWorld`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
#[require(TnuaRigidBodyTracker, TnuaProximitySensor, TnuaMotor)]
pub struct TnuaOxijoltCharacter {
    /// Deterministic logical entity ID in [`VanePhysicsWorld`].
    pub logical_id: u64,
}

/// Queue buffering `vane:game/character/set-locomotion` commands per tick.
#[derive(Resource, Debug, Default, Clone)]
pub struct CharacterLocomotionQueue {
    /// Latest locomotion command per character `logical_id`.
    pub commands: BTreeMap<u64, WitLocomotionCmd>,
}

impl CharacterLocomotionQueue {
    /// Sets or replaces the locomotion command for `logical_id`.
    pub fn set_locomotion(&mut self, logical_id: u64, cmd: WitLocomotionCmd) {
        self.commands.insert(logical_id, cmd);
    }
}

/// Bevy plugin integrating `bevy-tnua` (`f64`) sensors and motors with [`VanePhysicsWorld`].
#[derive(Debug, Clone)]
pub struct TnuaOxijoltPlugin {
    schedule: InternedScheduleLabel,
    gravity: Vector3,
}

impl Default for TnuaOxijoltPlugin {
    fn default() -> Self {
        Self::new(Update)
    }
}

impl TnuaOxijoltPlugin {
    /// Registers Tnua-`oxijolt` synchronization systems inside `schedule`.
    pub fn new(schedule: impl ScheduleLabel) -> Self {
        Self {
            schedule: schedule.intern(),
            gravity: BevyDVec3::new(0.0, -9.81, 0.0),
        }
    }

    /// Overrides default gravity vector when an entity has no explicit [`TnuaGravity`] component.
    #[must_use]
    pub fn with_gravity(mut self, gravity: Vector3) -> Self {
        self.gravity = gravity;
        self
    }
}

impl Plugin for TnuaOxijoltPlugin {
    fn build(&self, app: &mut App) {
        let default_gravity = self.gravity;
        app.init_resource::<CharacterLocomotionQueue>();

        if !app.is_plugin_added::<TnuaControllerPlugin<VaneCharacterScheme>>() {
            app.add_plugins(TnuaControllerPlugin::<VaneCharacterScheme>::new(
                self.schedule,
            ));
        }

        app.add_systems(
            self.schedule,
            (
                move |physics: Res<VanePhysicsWorld>,
                      logical_map: Query<(Entity, &TnuaOxijoltCharacter)>,
                      mut query: Query<(
                    &TnuaOxijoltCharacter,
                    &mut TnuaRigidBodyTracker,
                    &mut TnuaProximitySensor,
                    Option<&TnuaGravity>,
                    Option<&TnuaToggle>,
                )>| {
                    sync_oxijolt_to_tnua_sensors(
                        &physics,
                        default_gravity,
                        &logical_map,
                        &mut query,
                    );
                },
            )
                .in_set(TnuaPipelineSystems::Sensors),
        );

        app.add_systems(
            self.schedule,
            feed_locomotion_queue_to_tnua.in_set(TnuaUserControlsSystems),
        );

        app.add_systems(
            self.schedule,
            apply_tnua_motors_to_oxijolt.in_set(TnuaPipelineSystems::Motors),
        );
    }
}

fn sync_oxijolt_to_tnua_sensors(
    physics: &VanePhysicsWorld,
    default_gravity: Vector3,
    logical_map: &Query<(Entity, &TnuaOxijoltCharacter)>,
    query: &mut Query<(
        &TnuaOxijoltCharacter,
        &mut TnuaRigidBodyTracker,
        &mut TnuaProximitySensor,
        Option<&TnuaGravity>,
        Option<&TnuaToggle>,
    )>,
) {
    let mut id_to_entity = BTreeMap::new();
    for (ent, ch) in logical_map.iter() {
        id_to_entity.insert(ch.logical_id, ent);
    }

    for (ch, mut tracker, mut sensor, custom_gravity, toggle) in query.iter_mut() {
        if matches!(toggle, Some(TnuaToggle::Disabled)) {
            continue;
        }
        let Ok((pos, rot, vel)) = physics.read_kinematics(ch.logical_id) else {
            continue;
        };

        let tracker_gravity = custom_gravity.map_or(default_gravity, |g| g.0);
        tracker.translation = BevyDVec3::new(pos.x, pos.y, pos.z);
        tracker.rotation =
            bevy::math::Quat::from_xyzw(rot.x, rot.y, rot.z, rot.w).adjust_precision();
        tracker.velocity = BevyDVec3::new(
            f64::from(vel.linear.x),
            f64::from(vel.linear.y),
            f64::from(vel.linear.z),
        );
        tracker.angvel = BevyDVec3::new(
            f64::from(vel.angular.x),
            f64::from(vel.angular.y),
            f64::from(vel.angular.z),
        );
        tracker.gravity = tracker_gravity;

        // Cast ground/platform proximity ray ignoring the character's own collider.
        let local_cast_origin = sensor.cast_origin.f32();
        let rotated_origin = rot
            * glam::Vec3::new(
                local_cast_origin.x,
                local_cast_origin.y,
                local_cast_origin.z,
            );
        let origin = pos + rotated_origin.as_dvec3();
        let dir_raw = sensor.cast_direction.as_vec3();
        let dir_len =
            glam::Vec3::new(dir_raw.x, dir_raw.y, dir_raw.z) * sensor.cast_range.f32().max(0.05);

        sensor.output = physics
            .cast_ray_ignoring(origin, dir_len, Some(ch.logical_id))
            .ok()
            .flatten()
            .map(|hit| {
                let (entity_linvel, entity_angvel) = hit
                    .logical_id
                    .and_then(|id| physics.read_kinematics(id).ok())
                    .map_or((Vector3::ZERO, Vector3::ZERO), |(_, _, v)| {
                        (
                            BevyDVec3::new(
                                f64::from(v.linear.x),
                                f64::from(v.linear.y),
                                f64::from(v.linear.z),
                            ),
                            BevyDVec3::new(
                                f64::from(v.angular.x),
                                f64::from(v.angular.y),
                                f64::from(v.angular.z),
                            ),
                        )
                    });

                let hit_entity = hit
                    .logical_id
                    .and_then(|id| id_to_entity.get(&id).copied())
                    .unwrap_or(Entity::PLACEHOLDER);

                let hit_normal = bevy::math::Vec3::new(hit.normal.x, hit.normal.y, hit.normal.z);
                TnuaProximitySensorOutput {
                    entity: hit_entity,
                    proximity: f64::from(hit.distance),
                    normal: Dir3::new(hit_normal).unwrap_or(Dir3::Y),
                    entity_linvel,
                    entity_angvel,
                }
            });
    }
}

fn feed_locomotion_queue_to_tnua(
    queue: Res<CharacterLocomotionQueue>,
    mut query: Query<(
        &TnuaOxijoltCharacter,
        &mut TnuaController<VaneCharacterScheme>,
    )>,
) {
    for (ch, mut controller) in query.iter_mut() {
        let Some(cmd) = queue.commands.get(&ch.logical_id) else {
            continue;
        };
        let motion = BevyDVec3::new(
            f64::from(cmd.desired_velocity[0]),
            f64::from(cmd.desired_velocity[1]),
            f64::from(cmd.desired_velocity[2]),
        );
        let fwd_raw = bevy::math::Vec3::new(
            cmd.desired_forward[0],
            cmd.desired_forward[1],
            cmd.desired_forward[2],
        );
        controller.basis = TnuaBuiltinWalk {
            desired_motion: motion,
            desired_forward: Dir3::new(fwd_raw).ok(),
        };
        if cmd.jump {
            controller.action(VaneCharacterScheme::Jump(TnuaBuiltinJump::default()));
        }
        if cmd.crouch {
            controller.action(VaneCharacterScheme::Crouch(TnuaBuiltinCrouch));
        }
    }
}

fn apply_tnua_motors_to_oxijolt(
    time: Res<Time>,
    mut physics: ResMut<VanePhysicsWorld>,
    query: Query<(&TnuaOxijoltCharacter, &TnuaMotor, Option<&TnuaToggle>)>,
) {
    let dt = f64::from(time.delta_secs().max(1.0 / 120.0));

    for (ch, motor, toggle) in query.iter() {
        if !matches!(toggle, None | Some(TnuaToggle::Enabled)) {
            continue;
        }
        let Ok((_, _, mut vel)) = physics.read_kinematics(ch.logical_id) else {
            continue;
        };

        let dlin = motor.lin.calc_boost(dt).f32();
        let dang = motor.ang.calc_boost(dt).f32();

        vel.linear += glam::Vec3::new(dlin.x, dlin.y, dlin.z);
        vel.angular += glam::Vec3::new(dang.x, dang.y, dang.z);

        let _ = physics.set_velocity(
            ch.logical_id,
            VaneVelocity {
                linear: vel.linear,
                angular: vel.angular,
            },
        );
    }
}
