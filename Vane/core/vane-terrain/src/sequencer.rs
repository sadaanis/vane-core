//! Keyframe Sequencer (`bevy::curve`) & Active-Ragdoll Motor-Blend Handoff.

use bevy::curve::{Curve, UnevenSampleAutoCurve};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

use crate::TerrainError;

/// Single timed scalar or vector keyframe on a [`KeyframeTrack`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Keyframe {
    /// Timestamp in seconds (`>= 0.0`).
    pub time_sec: f32,
    /// Sample value at `time_sec`.
    pub value: f32,
}

/// Interpolated scalar animation track backed by Bevy's `UnevenSampleAutoCurve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyframeTrack {
    /// Target track label (e.g. `"camera.fov_deg"`, `"thruster.glow"`).
    pub name: String,
    /// Ordered timed keyframes (`>= 2` samples required to evaluate curve).
    pub keyframes: Vec<Keyframe>,
}

impl KeyframeTrack {
    /// Evaluates the track at `time_sec` using Bevy's `UnevenSampleAutoCurve`.
    ///
    /// # Errors
    /// Returns [`TerrainError::InvalidSequencerTrack`] if fewer than 2 valid keyframes exist.
    pub fn sample(&self, time_sec: f32) -> Result<f32, TerrainError> {
        let curve =
            UnevenSampleAutoCurve::new(self.keyframes.iter().map(|k| (k.time_sec, k.value)))
                .map_err(|err| TerrainError::InvalidSequencerTrack(format!("{err:?}")))?;
        Ok(curve.sample_clamped(time_sec))
    }

    /// Evaluates a `Vec3` component track across X/Y/Z tracks at `time_sec`.
    ///
    /// # Errors
    /// Returns [`TerrainError::InvalidSequencerTrack`] if any component track is invalid.
    pub fn sample_vec3(x: &Self, y: &Self, z: &Self, time_sec: f32) -> Result<Vec3, TerrainError> {
        Ok(Vec3::new(
            x.sample(time_sec)?,
            y.sample(time_sec)?,
            z.sample(time_sec)?,
        ))
    }
}

/// Active-ragdoll physical animation state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ActiveRagdollMode {
    /// Pure keyframed animation driving joint targets (`motor_blend = 1.0`).
    #[default]
    KinematicDriven,
    /// Hybrid spring-PD motor tracking keyframes while reacting to external impacts.
    HybridMotorBlend,
    /// Impact threshold exceeded: limp ragdoll physics (`motor_blend = 0.0`), recovering after cooldown.
    FullRagdoll,
}

/// Per-character active-ragdoll controller managing hit-reaction handoff & recovery.
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActiveRagdollHandoff {
    /// Current controller state.
    pub mode: ActiveRagdollMode,
    /// Blend weight `[0.0, 1.0]` applied to target joint motors (`1.0` = full keyframe follow).
    pub motor_blend: f32,
    /// Impulse threshold (`N·s`) that triggers transition into [`ActiveRagdollMode::FullRagdoll`].
    pub ragdoll_impulse_threshold: f32,
    /// Remaining seconds before transitioning from `FullRagdoll` back into `HybridMotorBlend`.
    pub recovery_timer_sec: f32,
}

impl Default for ActiveRagdollHandoff {
    fn default() -> Self {
        Self {
            mode: ActiveRagdollMode::KinematicDriven,
            motor_blend: 1.0,
            ragdoll_impulse_threshold: 45.0,
            recovery_timer_sec: 0.0,
        }
    }
}

impl ActiveRagdollHandoff {
    /// Registers a physical hit impulse (`N·s`), switching into [`ActiveRagdollMode::FullRagdoll`]
    /// when exceeding `ragdoll_impulse_threshold`.
    pub fn apply_impact_impulse(&mut self, impulse_ns: f32, recovery_delay_sec: f32) {
        if impulse_ns >= self.ragdoll_impulse_threshold {
            self.mode = ActiveRagdollMode::FullRagdoll;
            self.motor_blend = 0.0;
            self.recovery_timer_sec = recovery_delay_sec.max(0.1);
        } else if impulse_ns > 0.0 {
            self.mode = ActiveRagdollMode::HybridMotorBlend;
            let soften = (impulse_ns / self.ragdoll_impulse_threshold).clamp(0.0, 0.75);
            self.motor_blend = (1.0 - soften).clamp(0.25, 1.0);
        }
    }

    /// Advances active-ragdoll recovery over `dt_sec`, smoothly ramping `motor_blend` back toward `1.0`.
    pub fn step_recovery(&mut self, dt_sec: f32) {
        let dt = dt_sec.max(0.0);
        match self.mode {
            ActiveRagdollMode::KinematicDriven => {
                self.motor_blend = 1.0;
            }
            ActiveRagdollMode::FullRagdoll => {
                self.recovery_timer_sec = (self.recovery_timer_sec - dt).max(0.0);
                if self.recovery_timer_sec <= 0.0 {
                    self.mode = ActiveRagdollMode::HybridMotorBlend;
                }
            }
            ActiveRagdollMode::HybridMotorBlend => {
                self.motor_blend = (self.motor_blend + dt * 1.5).min(1.0);
                if self.motor_blend >= 0.999 {
                    self.mode = ActiveRagdollMode::KinematicDriven;
                    self.motor_blend = 1.0;
                }
            }
        }
    }
}
