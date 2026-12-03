//! Fixed-anchor multi-bubble physics orchestration (`oxijolt` `f64` bubbles + `big_space` cells).
//!
//! Architectural invariants:
//! - Each [`PhysicsBubble`] (orbital sector, planetary surface patch, or station interior) is
//!   permanently anchored to a **fixed [`CellCoord`]** in the authoritative 2 km `big_space` Grid.
//! - `oxijolt` (`double-precision` / `f64`) simulates the entire local bubble scale cleanly with
//!   **ZERO** per-cell rebasing on 2 km cell crossings.
//! - Smooth **velocity-preserving bubble handoffs** ([`PhysicsBubbleRegistry::transfer_entity`])
//!   occur ONLY when an entity transitions between parent bubbles (e.g., Orbit <-> Planet).

use std::collections::BTreeMap;

use bevy::prelude::Resource;
use big_space::prelude::CellCoord;
use glam::{DVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::big_space_bridge::{VANE_GRID_CELL_EDGE_F64, VaneBigPosition};
use crate::{
    PhysicsError, VanePhysicsBody, VanePhysicsConfig, VanePhysicsWorld, VaneTransform, VaneVelocity,
};

/// Unique deterministic identifier for an independent physics simulation bubble.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BubbleId(pub u64);

/// Physical domain represented by a [`PhysicsBubble`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicsBubbleKind {
    /// Zero-G deep-space or orbital combat sector.
    OrbitalSpace,
    /// Planetary surface patch with directional gravity.
    PlanetarySurface,
    /// Artificial gravity station interior.
    StationInterior,
}

/// Configuration for creating a fixed-anchor [`PhysicsBubble`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicsBubbleConfig {
    /// Deterministic bubble identifier.
    pub id: BubbleId,
    /// Domain kind (orbital, planetary surface, station).
    pub kind: PhysicsBubbleKind,
    /// Permanent integer grid cell anchor in the authoritative 2 km `big_space` Grid.
    pub anchor_cell: [i64; 3],
    /// Grid cell edge length in meters (default `2,000.0 m`).
    pub cell_edge_m: f64,
    /// Bubble-local gravity vector in `m/s^2` (`Vec3::ZERO` for orbital space).
    pub gravity: Vec3,
    /// Nominal active radius of this bubble in meters (informational for handoff triggers).
    pub radius_m: f64,
    /// Rollback snapshot ring capacity for this bubble.
    pub rollback_history_ticks: usize,
}

impl PhysicsBubbleConfig {
    /// Convenience constructor for a zero-G orbital bubble anchored at `anchor_cell`.
    pub const fn orbital(id: u64, anchor_cell: [i64; 3], radius_m: f64) -> Self {
        Self {
            id: BubbleId(id),
            kind: PhysicsBubbleKind::OrbitalSpace,
            anchor_cell,
            cell_edge_m: VANE_GRID_CELL_EDGE_F64,
            gravity: Vec3::ZERO,
            radius_m,
            rollback_history_ticks: 128,
        }
    }

    /// Convenience constructor for a planetary surface bubble anchored at `anchor_cell`.
    pub const fn planetary_surface(
        id: u64,
        anchor_cell: [i64; 3],
        gravity: Vec3,
        radius_m: f64,
    ) -> Self {
        Self {
            id: BubbleId(id),
            kind: PhysicsBubbleKind::PlanetarySurface,
            anchor_cell,
            cell_edge_m: VANE_GRID_CELL_EDGE_F64,
            gravity,
            radius_m,
            rollback_history_ticks: 128,
        }
    }

    /// Returns the native `big_space` [`CellCoord`] anchor.
    pub fn anchor_cell_coord(&self) -> CellCoord {
        CellCoord::new(
            self.anchor_cell[0],
            self.anchor_cell[1],
            self.anchor_cell[2],
        )
    }
}

/// Result of a raycast performed inside a [`PhysicsBubble`] expressed in global [`VaneBigPosition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleRayHit {
    /// Bubble in which the hit occurred.
    pub bubble_id: BubbleId,
    /// Struck logical entity ID, if tracked.
    pub logical_id: Option<u64>,
    /// Fraction along the ray segment in `[0.0, 1.0]`.
    pub fraction: f32,
    /// Distance in meters from ray origin.
    pub distance: f32,
    /// Outward surface normal.
    pub normal: Vec3,
    /// Exact double-precision global hit position in the authoritative `big_space` Grid.
    pub hit_position: VaneBigPosition,
}

/// Telemetry receipt returned by [`PhysicsBubbleRegistry::transfer_entity`] proving velocity- and
/// position-preserving handoff across parent bubbles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleTransferReceipt {
    /// Transferred entity logical ID.
    pub logical_id: u64,
    /// Source bubble ID.
    pub from_bubble: BubbleId,
    /// Destination bubble ID.
    pub to_bubble: BubbleId,
    /// Global position immediately before handoff.
    pub position_before: VaneBigPosition,
    /// Global position immediately after handoff in the destination bubble.
    pub position_after: VaneBigPosition,
    /// Global velocity immediately before handoff.
    pub velocity_before: VaneVelocity,
    /// Global velocity immediately after handoff.
    pub velocity_after: VaneVelocity,
}

/// Single fixed-anchor headless `oxijolt` (`f64`) physics island.
pub struct PhysicsBubble {
    config: PhysicsBubbleConfig,
    world: VanePhysicsWorld,
    specs: BTreeMap<u64, VanePhysicsBody>,
}

impl PhysicsBubble {
    /// Creates a new fixed-anchor [`PhysicsBubble`].
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if `oxijolt` fails to allocate the physics system.
    pub fn new(config: PhysicsBubbleConfig) -> Result<Self, PhysicsError> {
        let world = VanePhysicsWorld::new(VanePhysicsConfig {
            gravity: config.gravity,
            rollback_history_ticks: config.rollback_history_ticks,
        })?;
        Ok(Self {
            config,
            world,
            specs: BTreeMap::new(),
        })
    }

    /// Returns this bubble's immutable configuration (including its fixed `anchor_cell`).
    pub const fn config(&self) -> &PhysicsBubbleConfig {
        &self.config
    }

    /// Returns a shared reference to the underlying headless `oxijolt` [`VanePhysicsWorld`].
    pub const fn world(&self) -> &VanePhysicsWorld {
        &self.world
    }

    /// Returns a mutable reference to the underlying headless `oxijolt` [`VanePhysicsWorld`].
    pub const fn world_mut(&mut self) -> &mut VanePhysicsWorld {
        &mut self.world
    }

    /// Spawns a rigid body inside this bubble at global [`VaneBigPosition`] `big_pos`.
    ///
    /// Computes the bubble-local `f64` coordinate once relative to the fixed `anchor_cell` with
    /// zero global origin recentering.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if body creation fails.
    pub fn spawn_entity(
        &mut self,
        spec: VanePhysicsBody,
        big_pos: VaneBigPosition,
        rotation: Quat,
        velocity: VaneVelocity,
    ) -> Result<(), PhysicsError> {
        let local_f64 =
            big_pos.offset_from_anchor(self.config.anchor_cell_coord(), self.config.cell_edge_m);
        let xform = VaneTransform {
            position: local_f64,
            rotation,
            scale: Vec3::ONE,
        };
        self.world.spawn_body(&spec, &xform, &velocity)?;
        self.specs.insert(spec.logical_id, spec);
        Ok(())
    }

    /// Removes `logical_id` from this bubble and returns its stored [`VanePhysicsBody`] spec.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if Jolt refuses body removal.
    pub fn remove_entity(
        &mut self,
        logical_id: u64,
    ) -> Result<Option<VanePhysicsBody>, PhysicsError> {
        self.world.remove_body(logical_id)?;
        Ok(self.specs.remove(&logical_id))
    }

    /// Reads an entity's authoritative [`VaneBigPosition`], orientation, and velocity.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn read_big_pose(
        &self,
        logical_id: u64,
    ) -> Result<(VaneBigPosition, Quat, VaneVelocity), PhysicsError> {
        let (local_f64, rot, vel) = self.world.read_kinematics(logical_id)?;
        let big_pos = VaneBigPosition::from_anchor_offset(
            self.config.anchor_cell_coord(),
            local_f64,
            self.config.cell_edge_m,
        );
        Ok((big_pos, rot, vel))
    }

    /// Directly sets an entity's pose from an authoritative [`VaneBigPosition`].
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if the entity is unknown or Jolt rejects the pose.
    pub fn set_big_pose(
        &mut self,
        logical_id: u64,
        big_pos: VaneBigPosition,
        rotation: Quat,
    ) -> Result<(), PhysicsError> {
        let local_f64 =
            big_pos.offset_from_anchor(self.config.anchor_cell_coord(), self.config.cell_edge_m);
        self.world.set_pose(logical_id, local_f64, rotation)
    }

    /// Casts a ray from global `origin` along `direction_and_length` (meters) inside this bubble.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if ray parameters are invalid.
    pub fn cast_ray(
        &self,
        origin: &VaneBigPosition,
        direction_and_length: Vec3,
    ) -> Result<Option<BubbleRayHit>, PhysicsError> {
        let local_origin =
            origin.offset_from_anchor(self.config.anchor_cell_coord(), self.config.cell_edge_m);
        let hit = self.world.cast_ray(local_origin, direction_and_length)?;
        Ok(hit.map(|h| {
            let hit_position = VaneBigPosition::from_anchor_offset(
                self.config.anchor_cell_coord(),
                h.point,
                self.config.cell_edge_m,
            );
            BubbleRayHit {
                bubble_id: self.config.id,
                logical_id: h.logical_id,
                fraction: h.fraction,
                distance: h.distance,
                normal: h.normal,
                hit_position,
            }
        }))
    }
}

/// Registry managing multiple fixed-anchor [`PhysicsBubble`] islands and smooth velocity-preserving
/// entity handoffs between parent bubbles.
#[derive(Resource, Default)]
pub struct PhysicsBubbleRegistry {
    bubbles: BTreeMap<BubbleId, PhysicsBubble>,
    entity_bubble: BTreeMap<u64, BubbleId>,
    cell_edge_m: f64,
}

impl PhysicsBubbleRegistry {
    /// Creates a new bubble registry using the canonical 2 km grid cell edge (`2,000.0 m`).
    pub fn new() -> Self {
        Self {
            bubbles: BTreeMap::new(),
            entity_bubble: BTreeMap::new(),
            cell_edge_m: VANE_GRID_CELL_EDGE_F64,
        }
    }

    /// Creates and registers a fixed-anchor [`PhysicsBubble`].
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if `oxijolt` initialization fails.
    pub fn create_bubble(&mut self, config: PhysicsBubbleConfig) -> Result<BubbleId, PhysicsError> {
        let id = config.id;
        let bubble = PhysicsBubble::new(config)?;
        self.bubbles.insert(id, bubble);
        Ok(id)
    }

    /// Returns a shared reference to bubble `id`.
    pub fn bubble(&self, id: BubbleId) -> Option<&PhysicsBubble> {
        self.bubbles.get(&id)
    }

    /// Returns a mutable reference to bubble `id`.
    pub fn bubble_mut(&mut self, id: BubbleId) -> Option<&mut PhysicsBubble> {
        self.bubbles.get_mut(&id)
    }

    /// Returns which [`BubbleId`] currently owns `logical_id`.
    pub fn entity_bubble(&self, logical_id: u64) -> Option<BubbleId> {
        self.entity_bubble.get(&logical_id).copied()
    }

    /// Spawns `spec` inside `bubble_id` at authoritative global `big_pos`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] if `bubble_id` does not exist, or [`PhysicsError::Oxijolt`].
    pub fn spawn_entity(
        &mut self,
        bubble_id: BubbleId,
        spec: VanePhysicsBody,
        big_pos: VaneBigPosition,
        rotation: Quat,
        velocity: VaneVelocity,
    ) -> Result<(), PhysicsError> {
        let bubble = self
            .bubbles
            .get_mut(&bubble_id)
            .ok_or(PhysicsError::UnknownEntity(bubble_id.0))?;
        bubble.spawn_entity(spec, big_pos, rotation, velocity)?;
        self.entity_bubble.insert(spec.logical_id, bubble_id);
        Ok(())
    }

    /// Reads an entity's authoritative [`VaneBigPosition`], orientation, and velocity regardless
    /// of which bubble currently simulates it.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn read_big_pose(
        &self,
        logical_id: u64,
    ) -> Result<(BubbleId, VaneBigPosition, Quat, VaneVelocity), PhysicsError> {
        let bubble_id = self
            .entity_bubble
            .get(&logical_id)
            .copied()
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let bubble = self
            .bubbles
            .get(&bubble_id)
            .ok_or(PhysicsError::UnknownEntity(bubble_id.0))?;
        let (pos, rot, vel) = bubble.read_big_pose(logical_id)?;
        Ok((bubble_id, pos, rot, vel))
    }

    /// Updates an entity's authoritative [`VaneBigPosition`] and orientation inside its current bubble.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn set_big_pose(
        &mut self,
        logical_id: u64,
        big_pos: VaneBigPosition,
        rotation: Quat,
    ) -> Result<(), PhysicsError> {
        let bubble_id = self
            .entity_bubble
            .get(&logical_id)
            .copied()
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let bubble = self
            .bubbles
            .get_mut(&bubble_id)
            .ok_or(PhysicsError::UnknownEntity(bubble_id.0))?;
        bubble.set_big_pose(logical_id, big_pos, rotation)
    }

    /// Applies an instantaneous linear impulse (`N*s`) to `logical_id` inside its current bubble.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] or [`PhysicsError::Oxijolt`].
    pub fn add_impulse(&mut self, logical_id: u64, impulse: Vec3) -> Result<(), PhysicsError> {
        let bubble_id = self
            .entity_bubble
            .get(&logical_id)
            .copied()
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        let bubble = self
            .bubbles
            .get_mut(&bubble_id)
            .ok_or(PhysicsError::UnknownEntity(bubble_id.0))?;
        bubble.world_mut().add_impulse(logical_id, impulse)
    }

    /// Performs a smooth, velocity- and position-preserving handoff of `logical_id` from its
    /// current parent bubble to `target_bubble` (e.g., `OrbitalSpace` <-> `PlanetarySurface`).
    ///
    /// Preserves exact global double-precision position, quaternion orientation, linear velocity,
    /// and angular velocity across the bubble anchor change, optionally updating `gravity_factor`
    /// for the destination domain.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] if the entity or destination bubble is unknown,
    /// or [`PhysicsError::Oxijolt`] if Jolt body removal/recreation fails.
    pub fn transfer_entity(
        &mut self,
        logical_id: u64,
        target_bubble: BubbleId,
        target_gravity_factor: Option<f32>,
    ) -> Result<BubbleTransferReceipt, PhysicsError> {
        let source_bubble = self
            .entity_bubble
            .get(&logical_id)
            .copied()
            .ok_or(PhysicsError::UnknownEntity(logical_id))?;
        if !self.bubbles.contains_key(&target_bubble) {
            return Err(PhysicsError::UnknownEntity(target_bubble.0));
        }
        if source_bubble == target_bubble {
            let (_, pos, _, vel) = self.read_big_pose(logical_id)?;
            return Ok(BubbleTransferReceipt {
                logical_id,
                from_bubble: source_bubble,
                to_bubble: target_bubble,
                position_before: pos,
                position_after: pos,
                velocity_before: vel,
                velocity_after: vel,
            });
        }

        let (position_before, rot_before, velocity_before, mut spec) = {
            let src = self
                .bubbles
                .get_mut(&source_bubble)
                .ok_or(PhysicsError::UnknownEntity(source_bubble.0))?;
            let (pos, rot, vel) = src.read_big_pose(logical_id)?;
            let spec = src
                .remove_entity(logical_id)?
                .ok_or(PhysicsError::UnknownEntity(logical_id))?;
            (pos, rot, vel, spec)
        };

        if let Some(gf) = target_gravity_factor {
            spec.gravity_factor = gf;
        }

        let dst = self
            .bubbles
            .get_mut(&target_bubble)
            .ok_or(PhysicsError::UnknownEntity(target_bubble.0))?;
        dst.spawn_entity(spec, position_before, rot_before, velocity_before)?;
        self.entity_bubble.insert(logical_id, target_bubble);

        let (position_after, _, velocity_after) = dst.read_big_pose(logical_id)?;
        Ok(BubbleTransferReceipt {
            logical_id,
            from_bubble: source_bubble,
            to_bubble: target_bubble,
            position_before,
            position_after,
            velocity_before,
            velocity_after,
        })
    }

    /// Deterministically advances all registered physics bubbles in ascending [`BubbleId`] order.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if any bubble step fails.
    pub fn step_all(&mut self, dt_secs: f32) -> Result<(), PhysicsError> {
        for bubble in self.bubbles.values_mut() {
            let _ = bubble.world_mut().step_fixed(dt_secs)?;
        }
        Ok(())
    }

    /// Computes the exact single-precision displacement `(target - origin)` in meters between two
    /// tracked entities, even if they live in different bubbles millions of meters from `(0, 0, 0)`.
    pub fn relative_offset_f32(&self, origin_id: u64, target_id: u64) -> Option<Vec3> {
        let (_, origin_pos, _, _) = self.read_big_pose(origin_id).ok()?;
        let (_, target_pos, _, _) = self.read_big_pose(target_id).ok()?;
        Some(VaneBigPosition::relative_offset_f32(
            &origin_pos,
            &target_pos,
            self.cell_edge_m,
        ))
    }

    /// Computes the double-precision displacement `(target - origin)` in meters between two tracked
    /// entities.
    pub fn relative_offset_f64(&self, origin_id: u64, target_id: u64) -> Option<DVec3> {
        let (_, origin_pos, _, _) = self.read_big_pose(origin_id).ok()?;
        let (_, target_pos, _, _) = self.read_big_pose(target_id).ok()?;
        Some(VaneBigPosition::relative_offset_f64(
            &origin_pos,
            &target_pos,
            self.cell_edge_m,
        ))
    }

    /// Casts a ray inside `bubble_id` using authoritative global [`VaneBigPosition`] origin.
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if `bubble_id` is unknown or query parameters are invalid.
    pub fn cast_ray_in_bubble(
        &self,
        bubble_id: BubbleId,
        origin: &VaneBigPosition,
        direction_and_length: Vec3,
    ) -> Result<Option<BubbleRayHit>, PhysicsError> {
        let bubble = self
            .bubbles
            .get(&bubble_id)
            .ok_or(PhysicsError::UnknownEntity(bubble_id.0))?;
        bubble.cast_ray(origin, direction_and_length)
    }
}
