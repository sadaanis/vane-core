//! Deterministic floating-origin sector rebasing (`PhysicsWorld::rebase`).

use glam::{DVec3, Quat};

use crate::{PhysicsError, VanePhysicsWorld};

/// Summary returned after shifting the physics coordinate origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RebaseResult {
    /// Translation applied to local Jolt coordinates (`new_local = old_local + translation`).
    pub applied_translation: DVec3,
    /// Updated cumulative global origin offset (`global = local + new_origin_offset`).
    pub new_origin_offset: DVec3,
    /// Number of tracked bodies rebased in deterministic `logical_id` key order.
    pub body_count: usize,
}

impl VanePhysicsWorld {
    /// Shifts the physics world's local coordinate origin by `sector_shift` meters so local Jolt
    /// coordinates stay close to `(0, 0, 0)` while preserving exact global double-precision
    /// positions (`global = local + origin_offset`).
    ///
    /// For example, when the player moves `+2,000 m` along `+X`, calling
    /// `rebase_sector(DVec3::new(2000.0, 0.0, 0.0))` subtracts `2,000 m` from every Jolt body's
    /// local position and adds `+2,000 m` to `origin_offset`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if `oxijolt` rejects the rebase transform.
    pub fn rebase_sector(&mut self, sector_shift: DVec3) -> Result<RebaseResult, PhysicsError> {
        let ordered_bodies = self.bodies_in_key_order();
        let applied_translation = -sector_shift;
        self.inner
            .rebase(
                &ordered_bodies,
                Quat::IDENTITY.into(),
                applied_translation.into(),
            )
            .map_err(oxijolt::error::Error::from)?;
        self.origin_offset += sector_shift;
        Ok(RebaseResult {
            applied_translation,
            new_origin_offset: self.origin_offset,
            body_count: ordered_bodies.len(),
        })
    }
}
