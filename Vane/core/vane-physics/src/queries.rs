//! Deterministic raycast, sphere-overlap queries, and contact event types.

use glam::{DVec3, Quat, Vec3};
use oxijolt::prelude::*;

use crate::world::build_shape;
use crate::{PhysicsError, VaneCollider, VanePhysicsWorld};

/// Contact lifecycle phase reported by `oxijolt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaneContactKind {
    /// Bodies entered contact on this step.
    Added,
    /// Bodies remained in contact across consecutive steps.
    Persisted,
    /// Bodies separated on this step.
    Removed,
}

/// Deterministic contact event between two tracked logical entities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaneContactEvent {
    /// First logical entity ID.
    pub entity_a: u64,
    /// Second logical entity ID.
    pub entity_b: u64,
    /// Contact surface normal in world space.
    pub normal: Vec3,
    /// Penetration depth in meters.
    pub penetration_depth: f32,
    /// Lifecycle phase.
    pub kind: VaneContactKind,
}

/// Closest raycast hit mapped back to a deterministic logical entity ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaneRayHit {
    /// Logical entity ID of the struck body (if tracked).
    pub logical_id: Option<u64>,
    /// Underlying `oxijolt` [`BodyId`].
    pub body_id: BodyId,
    /// Fraction in `[0.0, 1.0]` along the ray segment.
    pub fraction: f32,
    /// Hit distance in meters from ray origin.
    pub distance: f32,
    /// Outward surface normal in world space.
    pub normal: Vec3,
    /// Double-precision world-space hit point.
    pub point: DVec3,
}

/// Shape overlap hit mapped back to a deterministic logical entity ID.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VaneOverlapHit {
    /// Logical entity ID of the overlapping body (if tracked).
    pub logical_id: Option<u64>,
    /// Underlying `oxijolt` [`BodyId`].
    pub body_id: BodyId,
    /// Outward surface normal of the obstacle.
    pub normal: Vec3,
    /// Deepest contact point on the overlapping body in global world coordinates.
    pub point_on_body: DVec3,
}

impl VanePhysicsWorld {
    /// Casts a ray from global `origin` along `direction_and_length` (meters) and returns the
    /// closest hit, if any.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if query parameters are non-finite or out of Jolt limits.
    pub fn cast_ray(
        &self,
        origin: DVec3,
        direction_and_length: Vec3,
    ) -> Result<Option<VaneRayHit>, PhysicsError> {
        self.cast_ray_ignoring(origin, direction_and_length, None)
    }

    /// Casts a ray from global `origin` along `direction_and_length` (meters), optionally
    /// ignoring `ignore_logical_id` (e.g. a character controller's own capsule), and returns the
    /// closest remaining hit.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if query parameters are non-finite or out of Jolt limits.
    pub fn cast_ray_ignoring(
        &self,
        origin: DVec3,
        direction_and_length: Vec3,
        ignore_logical_id: Option<u64>,
    ) -> Result<Option<VaneRayHit>, PhysicsError> {
        let local_origin = origin - self.origin_offset;
        let ray = RayCast::new(local_origin.into(), direction_and_length.into());
        let ignore_body = ignore_logical_id.and_then(|id| self.body_id(id));

        let hit = if let Some(ignored) = ignore_body {
            self.inner
                .cast_ray_all(&ray, &QueryFilter::default())
                .map_err(oxijolt::error::Error::from)?
                .into_iter()
                .find(|h| h.body != ignored)
        } else {
            self.inner
                .cast_ray(&ray, &QueryFilter::default())
                .map_err(oxijolt::error::Error::from)?
        };

        Ok(hit.map(|h| {
            let point = origin + direction_and_length.as_dvec3() * f64::from(h.fraction);
            VaneRayHit {
                logical_id: self.logical_id(h.body),
                body_id: h.body,
                fraction: h.fraction,
                distance: h.distance,
                normal: h.normal.into(),
                point,
            }
        }))
    }

    /// Tests a sphere at global `center` with `radius` meters against all bodies in the world.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if the sphere radius or coordinates are invalid.
    pub fn overlap_sphere(
        &self,
        center: DVec3,
        radius: f32,
    ) -> Result<Vec<VaneOverlapHit>, PhysicsError> {
        let shape = build_shape(VaneCollider::Sphere { radius })?;
        let local_center = center - self.origin_offset;
        let query = CollideShape::new(&shape, local_center.into(), Quat::IDENTITY.into());
        let hits = self
            .inner
            .collide_shape(&query, &QueryFilter::default())
            .map_err(oxijolt::error::Error::from)?;
        Ok(hits
            .into_iter()
            .map(|h| {
                let local_pt: DVec3 = h.point_on_body.into();
                VaneOverlapHit {
                    logical_id: self.logical_id(h.body),
                    body_id: h.body,
                    normal: h.normal.into(),
                    point_on_body: local_pt + self.origin_offset,
                }
            })
            .collect())
    }
}
