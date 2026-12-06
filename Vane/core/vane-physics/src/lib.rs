//! Deterministic double-precision headless `oxijolt` (Jolt Physics 5.6) ECS bridge for Project Vane.
//!
//! Designed to run identically inside:
//! - Outer/Worker headless authoritative dedicated servers (Linux & Windows)
//! - Native Bevy 0.20 clients (client-side prediction & misprediction rollback)
//! - Browser `wasm32-unknown-unknown` builds (via `oxijolt` single-threaded `double-precision`)

pub mod big_space_bridge;
pub mod bubbles;
pub mod constraints;
pub mod queries;
pub mod rebase;
pub mod rollback;
pub mod sync;
pub mod world;

use bevy::prelude::*;
use glam::{DVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use big_space_bridge::{
    AuthoritativeBigSpaceRoot, VANE_GRID_CELL_EDGE_F64, VANE_GRID_CELL_EDGE_M,
    VANE_GRID_SWITCH_THRESHOLD_M, VaneBigPosition, VaneBigSpaceCorePlugins, VaneBigSpacePlugin,
    VaneBigSpaceRoot, VaneCellCoord, VaneFloatingOrigin, VaneSpatialGrid, vane_authoritative_grid,
};
pub use bubbles::{
    BubbleId, BubbleRayHit, BubbleTransferReceipt, PhysicsBubble, PhysicsBubbleConfig,
    PhysicsBubbleKind, PhysicsBubbleRegistry,
};
pub use constraints::{BreakableConstraintSpec, BrokenConstraintEvent};
pub use oxijolt::BodyId;
pub use queries::{VaneContactEvent, VaneContactKind, VaneOverlapHit, VaneRayHit};
pub use rebase::RebaseResult;
pub use rollback::PhysicsRollbackBuffer;
pub use sync::{VanePhysicsPlugin, VanePhysicsSystems};
pub use world::VanePhysicsWorld;

/// Default fixed simulation frequency (`60 Hz`).
pub const FIXED_PHYSICS_HZ: f64 = 60.0;

/// Default fixed simulation delta time (`1 / 60 s`).
pub const FIXED_PHYSICS_DT: f32 = 1.0 / 60.0;

/// Errors returned by [`VanePhysicsWorld`] operations.
#[derive(Debug, Error)]
pub enum PhysicsError {
    /// Underlying `oxijolt` world, body, shape, query, or state recorder failure.
    #[error("oxijolt physics error: {0}")]
    Oxijolt(#[from] oxijolt::error::Error),
    /// Requested logical entity ID is not registered in the physics world.
    #[error("unknown physics entity id {0}")]
    UnknownEntity(u64),
    /// Requested constraint ID is not registered in the physics world.
    #[error("unknown physics constraint id {0}")]
    UnknownConstraint(u64),
    /// Requested rollback tick snapshot is not present in the ring buffer.
    #[error("missing physics rollback snapshot for tick {0}")]
    MissingRollbackTick(u32),
}

/// Authoritative double-precision world transform synchronized with `oxijolt` and replicated over
/// Lightyear.
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaneTransform {
    /// Double-precision world-space position in meters (`f64`).
    pub position: DVec3,
    /// Unit quaternion orientation.
    pub rotation: Quat,
    /// Non-uniform local visual scale.
    pub scale: Vec3,
}

impl Default for VaneTransform {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl VaneTransform {
    /// Constructs a transform at `position` with identity rotation and unit scale.
    pub const fn from_position(position: DVec3) -> Self {
        Self {
            position,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// Converts to a render-local Bevy [`Transform`] relative to `origin_offset`.
    pub fn to_render_transform(&self, origin_offset: DVec3) -> Transform {
        let local = (self.position - origin_offset).as_vec3();
        Transform {
            translation: local,
            rotation: self.rotation,
            scale: self.scale,
        }
    }
}

/// Authoritative linear and angular velocity synchronized with `oxijolt`.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct VaneVelocity {
    /// Linear velocity in meters per second.
    pub linear: Vec3,
    /// Angular velocity in radians per second.
    pub angular: Vec3,
}

/// Rigid body motion category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VaneBodyKind {
    /// Immovable static geometry (floors, stations, terrain).
    Static,
    /// Script-driven kinematic body.
    Kinematic,
    /// Fully simulated dynamic rigid body.
    Dynamic,
}

/// Primitive collider shape descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VaneCollider {
    /// Axis-aligned box defined by half-extents in meters.
    Box {
        /// Half-extents `(hx, hy, hz)` in meters.
        half_extents: Vec3,
    },
    /// Sphere defined by radius in meters.
    Sphere {
        /// Radius in meters.
        radius: f32,
    },
    /// Y-aligned capsule defined by cylinder half-height and hemisphere radius.
    Capsule {
        /// Half-height of the cylindrical midsection in meters.
        half_height: f32,
        /// Hemisphere radius in meters.
        radius: f32,
    },
}

/// Component binding a Bevy ECS [`Entity`] to a deterministic logical ID and `oxijolt` [`BodyId`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VanePhysicsBody {
    /// Deterministic logical entity identifier shared across server, clients, and Wasm guests.
    pub logical_id: u64,
    /// Rigid body motion kind.
    pub kind: VaneBodyKind,
    /// Collider geometry.
    pub collider: VaneCollider,
    /// Restitution (bounciness) in `[0.0, 1.0]`.
    pub restitution: f32,
    /// Surface friction coefficient.
    pub friction: f32,
    /// Linear damping factor.
    pub linear_damping: f32,
    /// Angular damping factor.
    pub angular_damping: f32,
    /// Per-body gravity multiplier (`0.0` for zero-G space flight, `1.0` for planetary gravity).
    pub gravity_factor: f32,
}

impl VanePhysicsBody {
    /// Creates a dynamic sphere body descriptor with sensible defaults.
    pub const fn dynamic_sphere(logical_id: u64, radius: f32) -> Self {
        Self {
            logical_id,
            kind: VaneBodyKind::Dynamic,
            collider: VaneCollider::Sphere { radius },
            restitution: 0.25,
            friction: 0.5,
            linear_damping: 0.05,
            angular_damping: 0.05,
            gravity_factor: 1.0,
        }
    }

    /// Creates a static box body descriptor with sensible defaults.
    pub const fn static_box(logical_id: u64, half_extents: Vec3) -> Self {
        Self {
            logical_id,
            kind: VaneBodyKind::Static,
            collider: VaneCollider::Box { half_extents },
            restitution: 0.2,
            friction: 0.6,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_factor: 0.0,
        }
    }
}

/// Configuration for [`VanePhysicsPlugin`] and [`VanePhysicsWorld`].
#[derive(Resource, Debug, Clone, Copy)]
pub struct VanePhysicsConfig {
    /// Global gravity vector in `m/s^2` (e.g. `Vec3::new(0.0, -9.81, 0.0)` or `Vec3::ZERO` in orbit).
    pub gravity: Vec3,
    /// Number of historical tick snapshots retained for deterministic misprediction rollback.
    pub rollback_history_ticks: usize,
}

impl Default for VanePhysicsConfig {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
            rollback_history_ticks: 128,
        }
    }
}
