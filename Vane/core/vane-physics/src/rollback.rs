//! Compact tick-indexed `oxijolt::WorldState` ring buffer for bit-identical misprediction rollback.

use std::collections::VecDeque;

use bevy::prelude::Resource;
use oxijolt::WorldState;

use crate::{PhysicsError, VanePhysicsWorld};

/// Fixed-capacity ring buffer storing deterministic `oxijolt::WorldState` snapshots keyed by
/// simulation tick index.
#[derive(Resource)]
pub struct PhysicsRollbackBuffer {
    max_ticks: usize,
    entries: VecDeque<(u32, WorldState)>,
}

impl PhysicsRollbackBuffer {
    /// Creates a rollback buffer holding up to `max_ticks` snapshots.
    pub fn new(max_ticks: usize) -> Self {
        let cap = max_ticks.max(1);
        Self {
            max_ticks: cap,
            entries: VecDeque::with_capacity(cap),
        }
    }

    /// Captures a bit-for-bit Jolt simulation snapshot for `tick`.
    pub fn capture(&mut self, tick: u32, world: &VanePhysicsWorld) {
        let state = world.inner.save_state();
        if let Some(pos) = self.entries.iter().position(|(t, _)| *t == tick) {
            self.entries[pos].1 = state;
            return;
        }
        if self.entries.len() >= self.max_ticks {
            self.entries.pop_front();
        }
        self.entries.push_back((tick, state));
    }

    /// Restores the `oxijolt` simulation state saved at `tick` and discards any newer speculative
    /// snapshots strictly greater than `tick`.
    ///
    /// # Errors
    /// Returns [`PhysicsError::MissingRollbackTick`] if `tick` has been evicted or never captured,
    /// or [`PhysicsError::Oxijolt`] if Jolt rejects the snapshot.
    pub fn restore(&mut self, tick: u32, world: &mut VanePhysicsWorld) -> Result<(), PhysicsError> {
        let pos = self
            .entries
            .iter()
            .position(|(t, _)| *t == tick)
            .ok_or(PhysicsError::MissingRollbackTick(tick))?;
        let state = &self.entries[pos].1;
        world
            .inner
            .restore_state(state)
            .map_err(oxijolt::error::Error::from)?;
        self.entries.truncate(pos + 1);
        Ok(())
    }

    /// Returns how many tick snapshots are currently buffered.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no snapshots are currently buffered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all buffered snapshots.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
