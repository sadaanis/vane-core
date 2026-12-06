//! Deterministic double-precision `oxijolt::PhysicsWorld` wrapper and entity registry.

use std::collections::BTreeMap;

use bevy::prelude::Resource;
use glam::{DVec3, Quat, Vec3};
use oxijolt::prelude::*;

use crate::constraints::BreakableConstraintRecord;
use crate::queries::{VaneContactEvent, VaneContactKind};
use crate::{
    PhysicsError, VaneBodyKind, VaneCollider, VanePhysicsBody, VanePhysicsConfig, VaneTransform,
    VaneVelocity,
};

/// Headless deterministic Jolt Physics 5.6 world resource with `double-precision` (`f64`)
/// coordinates and deterministic key-ordered entity mapping.
#[derive(Resource)]
pub struct VanePhysicsWorld {
    pub(crate) inner: PhysicsWorld,
    pub(crate) entity_to_body: BTreeMap<u64, BodyId>,
    pub(crate) body_to_entity: BTreeMap<BodyId, u64>,
    pub(crate) constraints: BTreeMap<u64, BreakableConstraintRecord>,
    pub(crate) origin_offset: DVec3,
    pub(crate) last_contacts: Vec<VaneContactEvent>,
}

impl VanePhysicsWorld {
    /// Creates a new headless deterministic `oxijolt` physics world with the given configuration.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if Jolt fails to allocate the physics system or configure
    /// gravity/event listeners.
    pub fn new(config: VanePhysicsConfig) -> Result<Self, PhysicsError> {
        let mut inner =
            PhysicsWorld::new(WorldSettings::default()).map_err(oxijolt::error::Error::from)?;
        inner
            .set_gravity(config.gravity.into())
            .map_err(oxijolt::error::Error::from)?;
        inner.set_event_settings(EventSettings::default().contacts(true));

        Ok(Self {
            inner,
            entity_to_body: BTreeMap::new(),
            body_to_entity: BTreeMap::new(),
            constraints: BTreeMap::new(),
            origin_offset: DVec3::ZERO,
            last_contacts: Vec::new(),
        })
    }

    /// Returns the cumulative floating-origin offset applied by [`Self::rebase_sector`].
    pub const fn origin_offset(&self) -> DVec3 {
        self.origin_offset
    }

    /// Registers and spawns a rigid body inside `oxijolt` for `spec.logical_id`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if shape or body creation fails.
    pub fn spawn_body(
        &mut self,
        spec: &VanePhysicsBody,
        transform: &VaneTransform,
        velocity: &VaneVelocity,
    ) -> Result<BodyId, PhysicsError> {
        self.spawn_body_inner(spec, transform, velocity, None)
    }

    /// Registers and spawns a dynamic or static rigid body with an explicit mass override (kg).
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if shape or body creation fails.
    pub fn spawn_body_with_mass(
        &mut self,
        spec: &VanePhysicsBody,
        transform: &VaneTransform,
        velocity: &VaneVelocity,
        mass_kg: f32,
    ) -> Result<BodyId, PhysicsError> {
        self.spawn_body_inner(spec, transform, velocity, Some(mass_kg))
    }

    fn spawn_body_inner(
        &mut self,
        spec: &VanePhysicsBody,
        transform: &VaneTransform,
        velocity: &VaneVelocity,
        mass_kg: Option<f32>,
    ) -> Result<BodyId, PhysicsError> {
        if let Some(existing) = self.entity_to_body.get(&spec.logical_id).copied() {
            return Ok(existing);
        }

        let shape = build_shape(spec.collider)?;
        let local_pos = transform.position - self.origin_offset;
        let mut settings = match spec.kind {
            VaneBodyKind::Static => BodySettings::new_static(),
            VaneBodyKind::Kinematic => BodySettings::new_kinematic(),
            VaneBodyKind::Dynamic => match mass_kg {
                Some(m) => BodySettings::new_dynamic().mass(m),
                None => BodySettings::new_dynamic(),
            },
        }
        .position(local_pos.into())
        .rotation(transform.rotation.into())
        .restitution(spec.restitution)
        .friction(spec.friction);

        if spec.kind != VaneBodyKind::Static {
            settings = settings
                .linear_velocity(velocity.linear.into())
                .angular_velocity(velocity.angular.into())
                .linear_damping(spec.linear_damping)
                .angular_damping(spec.angular_damping)
                .gravity_factor(spec.gravity_factor);
        }

        let body_id = self
            .inner
            .create_body(&shape, &settings)
            .map_err(oxijolt::error::Error::from)?;
        self.entity_to_body.insert(spec.logical_id, body_id);
        self.body_to_entity.insert(body_id, spec.logical_id);
        Ok(body_id)
    }

    /// Registers and spawns a static indexed triangle-mesh collider (e.g. 4 km planetary terrain
    /// patch) anchored at global `origin`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if `oxijolt` rejects the triangle mesh or body creation.
    pub fn spawn_static_trimesh(
        &mut self,
        logical_id: u64,
        origin: DVec3,
        vertices: &[Vec3],
        triangles: &[[u32; 3]],
        friction: f32,
        restitution: f32,
    ) -> Result<BodyId, PhysicsError> {
        if let Some(existing) = self.entity_to_body.get(&logical_id).copied() {
            return Ok(existing);
        }
        let jolt_verts: Vec<oxijolt::Vec3> = vertices.iter().map(|v| (*v).into()).collect();
        let (shape, _dropped) =
            Shape::new_mesh(&jolt_verts, triangles).map_err(oxijolt::error::Error::from)?;
        let local_pos = origin - self.origin_offset;
        let settings = BodySettings::new_static()
            .position(local_pos.into())
            .rotation(Quat::IDENTITY.into())
            .friction(friction)
            .restitution(restitution);
        let body_id = self
            .inner
            .create_body(&shape, &settings)
            .map_err(oxijolt::error::Error::from)?;
        self.entity_to_body.insert(logical_id, body_id);
        self.body_to_entity.insert(body_id, logical_id);
        Ok(body_id)
    }

    /// Removes and destroys the rigid body associated with `logical_id`, if present.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if Jolt refuses body removal.
    pub fn remove_body(&mut self, logical_id: u64) -> Result<(), PhysicsError> {
        if let Some(body_id) = self.entity_to_body.remove(&logical_id) {
            self.body_to_entity.remove(&body_id);
            self.inner
                .remove_body(body_id)
                .map_err(oxijolt::error::Error::from)?;
        }
        Ok(())
    }

    /// Looks up the `oxijolt` [`BodyId`] for `logical_id`.
    pub fn body_id(&self, logical_id: u64) -> Option<BodyId> {
        self.entity_to_body.get(&logical_id).copied()
    }

    /// Looks up the deterministic logical entity ID for an `oxijolt` [`BodyId`].
    pub fn logical_id(&self, body_id: BodyId) -> Option<u64> {
        self.body_to_entity.get(&body_id).copied()
    }

    /// Returns the dynamic body mass in kilograms, or `None` for static/kinematic bodies.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn body_mass(&self, logical_id: u64) -> Result<Option<f32>, PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let body = self
            .inner
            .body(body_id)
            .map_err(oxijolt::error::Error::from)?;
        Ok(body.mass())
    }

    /// Applies an instantaneous linear impulse (`N*s`) to a dynamic body and wakes it.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_impulse(&mut self, logical_id: u64, impulse: Vec3) -> Result<(), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let mut body = self
            .inner
            .body_mut(body_id)
            .map_err(oxijolt::error::Error::from)?;
        body.activate();
        body.add_impulse(impulse.into())
            .map_err(oxijolt::error::Error::from)?;
        Ok(())
    }

    /// Applies an instantaneous angular impulse (`N*m*s`) to a dynamic body and wakes it.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_angular_impulse(
        &mut self,
        logical_id: u64,
        angular_impulse: Vec3,
    ) -> Result<(), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let mut body = self
            .inner
            .body_mut(body_id)
            .map_err(oxijolt::error::Error::from)?;
        body.activate();
        body.add_angular_impulse(angular_impulse.into())
            .map_err(oxijolt::error::Error::from)?;
        Ok(())
    }

    /// Applies an instantaneous linear impulse (`N*s`) at a global world-space `world_position`
    /// (producing both linear impulse and lever-arm torque `(world_position - com) x impulse`).
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_impulse_at_position(
        &mut self,
        logical_id: u64,
        impulse: Vec3,
        world_position: DVec3,
    ) -> Result<(), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let local_point = world_position - self.origin_offset;
        let mut body = self
            .inner
            .body_mut(body_id)
            .map_err(oxijolt::error::Error::from)?;
        body.activate();
        body.add_impulse_at_point(impulse.into(), local_point.into())
            .map_err(oxijolt::error::Error::from)?;
        Ok(())
    }

    /// Applies a continuous force (`N`) integrated over `dt_secs` via deterministic impulse.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_force(
        &mut self,
        logical_id: u64,
        force: Vec3,
        dt_secs: f32,
    ) -> Result<(), PhysicsError> {
        self.add_impulse(logical_id, force * dt_secs)
    }

    /// Applies a continuous force (`N`) at global `world_position` integrated over `dt_secs`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_force_at_position(
        &mut self,
        logical_id: u64,
        force: Vec3,
        world_position: DVec3,
        dt_secs: f32,
    ) -> Result<(), PhysicsError> {
        self.add_impulse_at_position(logical_id, force * dt_secs, world_position)
    }

    /// Directly sets a body's linear and angular velocities (e.g. during authoritative correction).
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn set_velocity(
        &mut self,
        logical_id: u64,
        velocity: VaneVelocity,
    ) -> Result<(), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let mut body = self
            .inner
            .body_mut(body_id)
            .map_err(oxijolt::error::Error::from)?;
        body.activate();
        body.set_linear_velocity(velocity.linear.into())
            .map_err(oxijolt::error::Error::from)?;
        body.set_angular_velocity(velocity.angular.into())
            .map_err(oxijolt::error::Error::from)?;
        Ok(())
    }

    /// Directly teleports a body's pose to `position` (in global world coordinates) and `rotation`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn set_pose(
        &mut self,
        logical_id: u64,
        position: DVec3,
        rotation: Quat,
    ) -> Result<(), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let local_pos = position - self.origin_offset;
        let mut body = self
            .inner
            .body_mut(body_id)
            .map_err(oxijolt::error::Error::from)?;
        body.set_position_and_rotation(local_pos.into(), rotation.into(), Activation::Activate)
            .map_err(oxijolt::error::Error::from)?;
        Ok(())
    }

    /// Reads the current global double-precision pose and velocities of `logical_id`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn read_kinematics(
        &self,
        logical_id: u64,
    ) -> Result<(DVec3, Quat, VaneVelocity), PhysicsError> {
        let body_id = self
            .body_id(logical_id)
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let body = self
            .inner
            .body(body_id)
            .map_err(oxijolt::error::Error::from)?;
        let local_pos: DVec3 = body.position().into();
        let rot: Quat = body.rotation().into();
        let lin: Vec3 = body.linear_velocity().into();
        let ang: Vec3 = body.angular_velocity().into();
        Ok((
            local_pos + self.origin_offset,
            rot,
            VaneVelocity {
                linear: lin,
                angular: ang,
            },
        ))
    }

    /// Advances the deterministic Jolt simulation by one fixed step `dt_secs` and drains contact
    /// events into [`Self::last_contacts`].
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if stepping fails.
    pub fn step_fixed(&mut self, dt_secs: f32) -> Result<StepReport, PhysicsError> {
        let report = self
            .inner
            .step(dt_secs)
            .map_err(oxijolt::error::Error::from)?;
        let events = self.inner.take_events();
        self.last_contacts.clear();
        for ev in events.contacts {
            match ev {
                ContactEvent::Added { manifold, .. } => {
                    if let (Some(a), Some(b)) = (
                        self.logical_id(manifold.pair.body1),
                        self.logical_id(manifold.pair.body2),
                    ) {
                        self.last_contacts.push(VaneContactEvent {
                            entity_a: a,
                            entity_b: b,
                            normal: manifold.normal.into(),
                            penetration_depth: manifold.penetration_depth,
                            kind: VaneContactKind::Added,
                        });
                    }
                }
                ContactEvent::Persisted { manifold, .. } => {
                    if let (Some(a), Some(b)) = (
                        self.logical_id(manifold.pair.body1),
                        self.logical_id(manifold.pair.body2),
                    ) {
                        self.last_contacts.push(VaneContactEvent {
                            entity_a: a,
                            entity_b: b,
                            normal: manifold.normal.into(),
                            penetration_depth: manifold.penetration_depth,
                            kind: VaneContactKind::Persisted,
                        });
                    }
                }
                ContactEvent::Removed(pair) => {
                    if let (Some(a), Some(b)) =
                        (self.logical_id(pair.body1), self.logical_id(pair.body2))
                    {
                        self.last_contacts.push(VaneContactEvent {
                            entity_a: a,
                            entity_b: b,
                            normal: Vec3::ZERO,
                            penetration_depth: 0.0,
                            kind: VaneContactKind::Removed,
                        });
                    }
                }
            }
        }
        Ok(report)
    }

    /// Returns contact events recorded during the most recent [`Self::step_fixed`].
    pub fn last_contacts(&self) -> &[VaneContactEvent] {
        &self.last_contacts
    }

    /// Computes a deterministic 256-bit BLAKE3 digest of every tracked body's global pose and
    /// velocity in canonical `logical_id` order (used for zero-desync rollback & replay verification).
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if any tracked body cannot be queried.
    pub fn state_hash(&self) -> Result<[u8; 32], PhysicsError> {
        let mut hasher = blake3::Hasher::new();
        for &logical_id in self.entity_to_body.keys() {
            let (pos, rot, vel) = self.read_kinematics(logical_id)?;
            hasher.update(&logical_id.to_le_bytes());
            for c in pos.to_array() {
                hasher.update(&c.to_bits().to_le_bytes());
            }
            for c in rot.to_array() {
                hasher.update(&c.to_bits().to_le_bytes());
            }
            for c in vel.linear.to_array() {
                hasher.update(&c.to_bits().to_le_bytes());
            }
            for c in vel.angular.to_array() {
                hasher.update(&c.to_bits().to_le_bytes());
            }
        }
        Ok(*hasher.finalize().as_bytes())
    }

    /// Returns all tracked `BodyId`s ordered deterministically by ascending `logical_id`.
    pub(crate) fn bodies_in_key_order(&self) -> Vec<BodyId> {
        self.entity_to_body.values().copied().collect()
    }
}

pub(crate) fn build_shape(collider: VaneCollider) -> Result<Shape, PhysicsError> {
    let shape = match collider {
        VaneCollider::Box { half_extents } => {
            Shape::new_box(half_extents.into()).map_err(oxijolt::error::Error::from)?
        }
        VaneCollider::Sphere { radius } => {
            Shape::new_sphere(radius).map_err(oxijolt::error::Error::from)?
        }
        VaneCollider::Capsule {
            half_height,
            radius,
        } => Shape::new_capsule(half_height, radius).map_err(oxijolt::error::Error::from)?,
    };
    Ok(shape)
}
