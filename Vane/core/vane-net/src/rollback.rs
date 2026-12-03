//! Deterministic Host/Guest Rollback Coordinator (`oxijolt` + Wasmtime + JSONL traces).

use std::collections::{BTreeMap, VecDeque};

use glam::{DVec3, Quat};
use serde::{Deserialize, Serialize};
use vane_physics::{PhysicsRollbackBuffer, VanePhysicsWorld, VaneTransform, VaneVelocity};
use vane_traits::WasmHost;

use crate::NetError;
use crate::components::GuestStateBag;

/// Authoritative server state snapshot for one entity at a confirmed tick `T`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthoritativeEntityState {
    /// Deterministic logical entity ID.
    pub logical_id: u64,
    /// Authoritative double-precision transform at tick `T`.
    pub transform: VaneTransform,
    /// Authoritative velocities at tick `T`.
    pub velocity: VaneVelocity,
    /// Authoritative opaque Wasm guest rollback bytes (`<= 16 KiB`).
    pub guest_state: GuestStateBag,
}

/// Structured JSONL trace record emitted on every rollback replay (matching `lightyear_debug`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollbackTraceEntry {
    /// Current client tick when mismatch was detected.
    pub current_tick: u32,
    /// Confirmed historical tick `T` that the client rewound to.
    pub rollback_to_tick: u32,
    /// Number of ticks deterministically re-simulated (`current_tick - rollback_to_tick`).
    pub resimulated_ticks: u32,
    /// Maximum Euclidean position discrepancy in meters before rollback.
    pub max_position_error_m: f64,
    /// Total Wasm guest rollback bytes restored across entities.
    pub guest_bytes_restored: usize,
    /// Hex-encoded BLAKE3 digest of the physics world immediately after replay convergence.
    pub post_replay_physics_hash: String,
}

#[derive(Debug, Clone)]
struct PredictedTickSnapshot {
    tick: u32,
    entities: BTreeMap<u64, AuthoritativeEntityState>,
}

/// Coordinates deterministic Host (`oxijolt`) + Guest (Wasmtime `save/load_rollback_state`)
/// snapshots, misprediction detection, rewind + replay, and JSONL diagnostic tracing.
pub struct VaneRollbackCoordinator {
    physics_history: PhysicsRollbackBuffer,
    predicted_history: VecDeque<PredictedTickSnapshot>,
    max_history: usize,
    position_epsilon_m: f64,
    velocity_epsilon: f32,
    traces: Vec<RollbackTraceEntry>,
    total_rollbacks: u64,
}

impl VaneRollbackCoordinator {
    /// Creates a rollback coordinator retaining `max_history` ticks with configurable position and
    /// velocity misprediction thresholds.
    pub fn new(max_history: usize, position_epsilon_m: f64, velocity_epsilon: f32) -> Self {
        let cap = max_history.max(1);
        Self {
            physics_history: PhysicsRollbackBuffer::new(cap),
            predicted_history: VecDeque::with_capacity(cap),
            max_history: cap,
            position_epsilon_m,
            velocity_epsilon,
            traces: Vec::new(),
            total_rollbacks: 0,
        }
    }

    /// Captures a complete Host (`oxijolt`) + Guest (Wasmtime) snapshot for `tick`.
    ///
    /// # Errors
    /// Returns [`NetError`] if reading physics kinematics or guest rollback state fails.
    pub fn capture_tick(
        &mut self,
        tick: u32,
        entity_ids: &[u64],
        physics: &VanePhysicsWorld,
        guest: &mut dyn WasmHost,
        guest_budget_ms: u64,
    ) -> Result<(), NetError> {
        self.physics_history.capture(tick, physics);

        let mut entities = BTreeMap::new();
        for &logical_id in entity_ids {
            let (pos, rot, vel) = physics.read_kinematics(logical_id)?;
            let guest_bytes = guest.save_rollback_state(logical_id, guest_budget_ms)?;
            let bag = GuestStateBag::try_from_slice(&guest_bytes)?;
            entities.insert(
                logical_id,
                AuthoritativeEntityState {
                    logical_id,
                    transform: VaneTransform {
                        position: pos,
                        rotation: rot,
                        scale: glam::Vec3::ONE,
                    },
                    velocity: vel,
                    guest_state: bag,
                },
            );
        }

        if let Some(pos) = self.predicted_history.iter().position(|s| s.tick == tick) {
            self.predicted_history[pos].entities = entities;
            return Ok(());
        }
        if self.predicted_history.len() >= self.max_history {
            self.predicted_history.pop_front();
        }
        self.predicted_history
            .push_back(PredictedTickSnapshot { tick, entities });
        Ok(())
    }

    /// Compares authoritative server state at `confirmed_tick` against local predicted history.
    ///
    /// If any tracked entity diverges beyond tolerances (or guest state bytes differ), performs
    /// full Host + Guest rollback to `confirmed_tick`, applies authoritative state, replays
    /// `confirmed_tick + 1 ..= current_tick` via `step_one_tick`, and records a JSONL trace entry.
    ///
    /// Returns `Ok(true)` if a rollback occurred, or `Ok(false)` if prediction already matched.
    ///
    /// # Errors
    /// Returns [`NetError`] if rollback restore or replay fails.
    pub fn reconcile<F>(
        &mut self,
        confirmed_tick: u32,
        current_tick: u32,
        confirmed_entities: &[AuthoritativeEntityState],
        physics: &mut VanePhysicsWorld,
        guest: &mut dyn WasmHost,
        guest_budget_ms: u64,
        mut step_one_tick: F,
    ) -> Result<bool, NetError>
    where
        F: FnMut(u32, &mut VanePhysicsWorld, &mut dyn WasmHost) -> Result<(), NetError>,
    {
        if confirmed_tick > current_tick {
            return Ok(false);
        }

        // Check whether predicted history at `confirmed_tick` diverges from server authority.
        let mut max_pos_err = 0.0_f64;
        let mut mismatch = false;

        if let Some(pred) = self
            .predicted_history
            .iter()
            .find(|s| s.tick == confirmed_tick)
        {
            for auth in confirmed_entities {
                match pred.entities.get(&auth.logical_id) {
                    Some(local) => {
                        let pos_err = (local.transform.position - auth.transform.position).length();
                        max_pos_err = max_pos_err.max(pos_err);
                        let vel_err = (local.velocity.linear - auth.velocity.linear).length();
                        let guest_diff = local.guest_state != auth.guest_state;
                        if pos_err > self.position_epsilon_m
                            || vel_err > self.velocity_epsilon
                            || guest_diff
                        {
                            mismatch = true;
                        }
                    }
                    None => mismatch = true,
                }
            }
        } else {
            // Snapshot evicted or arrived before first capture: hard-apply authority without rewind.
            for auth in confirmed_entities {
                physics.set_pose(
                    auth.logical_id,
                    auth.transform.position,
                    auth.transform.rotation,
                )?;
                physics.set_velocity(auth.logical_id, auth.velocity)?;
                guest.load_rollback_state(
                    auth.logical_id,
                    auth.guest_state.as_slice(),
                    guest_budget_ms,
                )?;
            }
            return Ok(true);
        }

        if !mismatch {
            return Ok(false);
        }

        // 1. Restore oxijolt solver + broadphase + contact cache to `confirmed_tick`.
        self.physics_history.restore(confirmed_tick, physics)?;

        // 2. Apply authoritative Host transforms/velocities + Guest rollback state bytes.
        let mut guest_bytes_restored = 0usize;
        let mut tracked_ids = Vec::with_capacity(confirmed_entities.len());
        for auth in confirmed_entities {
            tracked_ids.push(auth.logical_id);
            physics.set_pose(
                auth.logical_id,
                auth.transform.position,
                auth.transform.rotation,
            )?;
            physics.set_velocity(auth.logical_id, auth.velocity)?;
            guest.load_rollback_state(
                auth.logical_id,
                auth.guest_state.as_slice(),
                guest_budget_ms,
            )?;
            guest_bytes_restored += auth.guest_state.as_slice().len();
        }

        // Discard stale predicted history strictly newer than `confirmed_tick`, update baseline.
        while self
            .predicted_history
            .back()
            .is_some_and(|s| s.tick > confirmed_tick)
        {
            self.predicted_history.pop_back();
        }
        self.capture_tick(
            confirmed_tick,
            &tracked_ids,
            physics,
            guest,
            guest_budget_ms,
        )?;

        // 3. Deterministically replay `confirmed_tick + 1 ..= current_tick`.
        for replay_tick in (confirmed_tick + 1)..=current_tick {
            step_one_tick(replay_tick, physics, guest)?;
            self.capture_tick(replay_tick, &tracked_ids, physics, guest, guest_budget_ms)?;
        }

        // 4. Emit JSONL diagnostic trace entry.
        let hash = physics.state_hash()?;
        let hash_hex = hash.iter().fold(String::with_capacity(64), |mut acc, b| {
            use std::fmt::Write;
            let _ = write!(&mut acc, "{b:02x}");
            acc
        });

        self.total_rollbacks += 1;
        self.traces.push(RollbackTraceEntry {
            current_tick,
            rollback_to_tick: confirmed_tick,
            resimulated_ticks: current_tick.saturating_sub(confirmed_tick),
            max_position_error_m: max_pos_err,
            guest_bytes_restored,
            post_replay_physics_hash: hash_hex,
        });

        Ok(true)
    }

    /// Returns the total number of rollback replays executed.
    pub const fn total_rollbacks(&self) -> u64 {
        self.total_rollbacks
    }

    /// Serializes all recorded rollback trace entries as newline-delimited JSON (JSONL).
    ///
    /// # Errors
    /// Returns [`NetError::Codec`] if JSON serialization fails.
    pub fn export_jsonl_traces(&self) -> Result<String, NetError> {
        let mut out = String::new();
        for entry in &self.traces {
            let line = serde_json::to_string(entry)
                .map_err(|err| NetError::Codec(format!("trace json encode failed: {err}")))?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }

    /// Helper computing maximum Euclidean error between two authoritative entity sets.
    pub fn max_position_divergence(a: &[(u64, DVec3, Quat)], b: &[(u64, DVec3, Quat)]) -> f64 {
        let mut max_err = 0.0_f64;
        for (id_a, pos_a, _) in a {
            if let Some((_, pos_b, _)) = b.iter().find(|(id_b, _, _)| id_b == id_a) {
                max_err = max_err.max((*pos_a - *pos_b).length());
            }
        }
        max_err
    }
}
