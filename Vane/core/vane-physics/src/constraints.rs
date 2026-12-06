//! Deterministic breakable fixed constraints for multi-part rigid bodies (e.g. 5-part ship hulls).

use oxijolt::{ConstraintId, ConstraintSpace, FixedConstraint, FixedConstraintSettings};

use crate::{PhysicsError, VanePhysicsWorld};

/// Specification for a breakable fixed weld constraint between two tracked entities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreakableConstraintSpec {
    /// First logical entity ID (e.g. ship cockpit core).
    pub logical_id_a: u64,
    /// Second logical entity ID (e.g. detachable left wing).
    pub logical_id_b: u64,
    /// Linear solver reaction impulse threshold (`N*s`) beyond which the weld shears off.
    pub break_impulse_linear: f32,
    /// Angular solver reaction impulse threshold (`N*m*s`) beyond which the weld shears off.
    pub break_impulse_angular: f32,
}

/// Event emitted when a breakable constraint detaches due to solver reaction thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrokenConstraintEvent {
    /// Deterministic constraint ID.
    pub constraint_id: u64,
    /// First logical entity ID.
    pub logical_id_a: u64,
    /// Second logical entity ID.
    pub logical_id_b: u64,
    /// Observed linear solver impulse (`N*s`) at break time.
    pub linear_impulse: f32,
    /// Observed angular solver impulse (`N*m*s`) at break time.
    pub angular_impulse: f32,
}

#[derive(Debug, Clone)]
pub(crate) struct BreakableConstraintRecord {
    pub(crate) oxijolt_id: ConstraintId<FixedConstraint>,
    pub(crate) spec: BreakableConstraintSpec,
}

impl VanePhysicsWorld {
    /// Joins two tracked bodies (`spec.logical_id_a`, `spec.logical_id_b`) with a breakable fixed
    /// weld constraint keyed by deterministic `constraint_id`.
    ///
    /// Uses `FixedConstraintSettings::auto_detect_point(true)` in world space so both bodies keep
    /// their exact relative pose until sheared off by excessive impulse or [`Self::detach_constraint`].
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownEntity`] if either body is unregistered, or
    /// [`PhysicsError::Oxijolt`] if constraint creation fails.
    pub fn create_breakable_fixed_constraint(
        &mut self,
        constraint_id: u64,
        spec: BreakableConstraintSpec,
    ) -> Result<(), PhysicsError> {
        if self.constraints.contains_key(&constraint_id) {
            return Ok(());
        }
        let body_a = self
            .body_id(spec.logical_id_a)
            .ok_or(PhysicsError::UnknownEntity(spec.logical_id_a))?;
        let body_b = self
            .body_id(spec.logical_id_b)
            .ok_or(PhysicsError::UnknownEntity(spec.logical_id_b))?;
        let settings = FixedConstraintSettings::default()
            .space(ConstraintSpace::WorldSpace)
            .auto_detect_point(true);
        let oxijolt_id = self
            .inner
            .create_constraint(body_a, body_b, &settings)
            .map_err(oxijolt::error::Error::from)?;
        self.constraints.insert(
            constraint_id,
            BreakableConstraintRecord { oxijolt_id, spec },
        );
        Ok(())
    }

    /// Returns whether `constraint_id` is currently enabled (intact).
    ///
    /// Reading directly from `oxijolt` preserves rollback accuracy across [`crate::PhysicsRollbackBuffer::restore`].
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownConstraint`] or [`PhysicsError::Oxijolt`].
    pub fn is_constraint_enabled(&self, constraint_id: u64) -> Result<bool, PhysicsError> {
        let rec = self
            .constraints
            .get(&constraint_id)
            .ok_or(PhysicsError::UnknownConstraint(constraint_id))?;
        let c = self
            .inner
            .constraint(rec.oxijolt_id)
            .map_err(oxijolt::error::Error::from)?;
        Ok(c.is_enabled())
    }

    /// Detaches (disables) a breakable constraint without changing Jolt's structural epoch so
    /// [`crate::PhysicsRollbackBuffer`] snapshots remain valid across rewind/replay.
    ///
    /// Returns `true` if the constraint transitioned from enabled to disabled, or `false` if it was
    /// already detached.
    ///
    /// # Errors
    /// Returns [`PhysicsError::UnknownConstraint`] or [`PhysicsError::Oxijolt`].
    pub fn detach_constraint(&mut self, constraint_id: u64) -> Result<bool, PhysicsError> {
        let oxijolt_id = self
            .constraints
            .get(&constraint_id)
            .map(|r| r.oxijolt_id)
            .ok_or(PhysicsError::UnknownConstraint(constraint_id))?;
        let mut c = self
            .inner
            .constraint_mut(oxijolt_id)
            .map_err(oxijolt::error::Error::from)?;
        if !c.is_enabled() {
            return Ok(false);
        }
        c.set_enabled(false);
        Ok(true)
    }

    /// Permanently removes `constraint_id` from the physics world (updates structural epoch).
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if Jolt rejects removal.
    pub fn remove_constraint(&mut self, constraint_id: u64) -> Result<(), PhysicsError> {
        if let Some(rec) = self.constraints.remove(&constraint_id) {
            self.inner
                .remove_constraint(rec.oxijolt_id)
                .map_err(oxijolt::error::Error::from)?;
        }
        Ok(())
    }

    /// Evaluates solver reaction impulses on all active breakable constraints in deterministic
    /// `constraint_id` order and detaches any whose linear or angular impulse exceeds thresholds.
    ///
    /// # Errors
    /// Returns [`PhysicsError::Oxijolt`] if constraint inspection or disabling fails.
    pub fn poll_broken_constraints(&mut self) -> Result<Vec<BrokenConstraintEvent>, PhysicsError> {
        let mut exceeded: Vec<BrokenConstraintEvent> = Vec::new();
        for (&constraint_id, rec) in &self.constraints {
            let c = self
                .inner
                .constraint(rec.oxijolt_id)
                .map_err(oxijolt::error::Error::from)?;
            if !c.is_enabled() {
                continue;
            }
            let lin_vec: glam::Vec3 = c.total_lambda_position().into();
            let ang_vec: glam::Vec3 = c.total_lambda_rotation().into();
            let lin = lin_vec.length();
            let ang = ang_vec.length();
            if lin > rec.spec.break_impulse_linear || ang > rec.spec.break_impulse_angular {
                exceeded.push(BrokenConstraintEvent {
                    constraint_id,
                    logical_id_a: rec.spec.logical_id_a,
                    logical_id_b: rec.spec.logical_id_b,
                    linear_impulse: lin,
                    angular_impulse: ang,
                });
            }
        }
        for ev in &exceeded {
            if let Some(rec) = self.constraints.get(&ev.constraint_id) {
                let mut c = self
                    .inner
                    .constraint_mut(rec.oxijolt_id)
                    .map_err(oxijolt::error::Error::from)?;
                c.set_enabled(false);
            }
        }
        Ok(exceeded)
    }
}
