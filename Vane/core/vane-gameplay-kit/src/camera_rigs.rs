//! Host-managed camera rigs running outside deterministic rollback for 60–240+ FPS framing.
//!
//! All rig blending and cosmetic shake decays execute smoothly inside the host render schedule
//! and never perturb deterministic server/client physics state.

use bevy::prelude::*;
use glam::{Quat, Vec3};
use vane_wasm_host::WitCameraRigMode;

/// Configured host camera rig target set via `vane:game/camera`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraRigTarget {
    /// Active rig topology.
    pub mode: WitCameraRigMode,
    /// Logical entity ID tracked by the camera.
    pub target_entity: u64,
    /// Offset in target-local coordinates (meters).
    pub local_offset: Vec3,
    /// Vertical field of view in degrees.
    pub fov_deg: f32,
}

impl Default for CameraRigTarget {
    fn default() -> Self {
        Self {
            mode: WitCameraRigMode::ThirdPersonSpring,
            target_entity: 0,
            local_offset: Vec3::new(0.0, 2.0, 6.0),
            fov_deg: 75.0,
        }
    }
}

/// Host camera rig runtime tracking rig transitions and trauma-based camera shake.
#[derive(Resource, Debug, Clone)]
pub struct HostCameraRigState {
    /// Target rig configuration.
    pub current: CameraRigTarget,
    /// Previous rig configuration while blending.
    pub previous: CameraRigTarget,
    /// Remaining blend time in seconds.
    pub blend_remaining_secs: f32,
    /// Total blend duration in seconds.
    pub blend_duration_secs: f32,
    /// Active shake intensity in `[0.0, 1.0]`.
    pub shake_intensity: f32,
    /// Remaining shake decay duration in seconds.
    pub shake_remaining_secs: f32,
    /// Accumulated shake phase accumulator (deterministic visual clock).
    pub shake_phase: f32,
}

impl Default for HostCameraRigState {
    fn default() -> Self {
        let def = CameraRigTarget::default();
        Self {
            current: def,
            previous: def,
            blend_remaining_secs: 0.0,
            blend_duration_secs: 0.0,
            shake_intensity: 0.0,
            shake_remaining_secs: 0.0,
            shake_phase: 0.0,
        }
    }
}

impl HostCameraRigState {
    /// Transitions smoothly to a new camera rig configuration over `blend_secs`.
    pub fn set_rig(
        &mut self,
        mode: WitCameraRigMode,
        target_entity: u64,
        local_offset: Vec3,
        fov_deg: f32,
        blend_secs: f32,
    ) {
        self.previous = self.current;
        self.current = CameraRigTarget {
            mode,
            target_entity,
            local_offset,
            fov_deg: if fov_deg.is_finite() {
                fov_deg.clamp(30.0, 130.0)
            } else {
                75.0
            },
        };
        let dur = if blend_secs.is_finite() {
            blend_secs.max(0.0)
        } else {
            0.0
        };
        self.blend_duration_secs = dur;
        self.blend_remaining_secs = dur;
    }

    /// Adds cosmetic non-rollback camera shake trauma decaying over `duration_secs`.
    pub fn add_shake(&mut self, intensity: f32, duration_secs: f32) {
        if !intensity.is_finite() || !duration_secs.is_finite() || duration_secs <= 0.0 {
            return;
        }
        self.shake_intensity = (self.shake_intensity + intensity.clamp(0.0, 1.0)).min(1.0);
        self.shake_remaining_secs = self.shake_remaining_secs.max(duration_secs);
    }

    /// Advances blend and shake decay by `dt_secs` and returns the smoothed blend factor in
    /// `[0.0, 1.0]` (`1.0` = fully on `current`).
    pub fn step(&mut self, dt_secs: f32) -> f32 {
        let dt = dt_secs.max(0.0);
        self.shake_phase += dt * 37.0;

        if self.shake_remaining_secs > 0.0 {
            self.shake_remaining_secs = (self.shake_remaining_secs - dt).max(0.0);
            if self.shake_remaining_secs <= 1e-5 {
                self.shake_intensity = 0.0;
            }
        } else {
            self.shake_intensity = 0.0;
        }

        if self.blend_remaining_secs > 0.0 && self.blend_duration_secs > 1e-5 {
            self.blend_remaining_secs = (self.blend_remaining_secs - dt).max(0.0);
            let t = 1.0 - (self.blend_remaining_secs / self.blend_duration_secs);
            t * t * (3.0 - 2.0 * t)
        } else {
            self.blend_remaining_secs = 0.0;
            1.0
        }
    }

    /// Evaluates the current local camera transform relative to the target's pose `(pos, rot)`,
    /// returning `(camera_position, camera_rotation, fov_deg)`.
    pub fn evaluate_pose(&self, target_pos: Vec3, target_rot: Quat) -> (Vec3, Quat, f32) {
        let t = if self.blend_duration_secs > 1e-5 && self.blend_remaining_secs > 0.0 {
            let linear = 1.0 - (self.blend_remaining_secs / self.blend_duration_secs);
            linear * linear * (3.0 - 2.0 * linear)
        } else {
            1.0
        };

        let offset = self
            .previous
            .local_offset
            .lerp(self.current.local_offset, t);
        let fov = self.previous.fov_deg + (self.current.fov_deg - self.previous.fov_deg) * t;

        let trauma = self.shake_intensity * self.shake_intensity;
        let shake_offset = if trauma > 1e-5 {
            Vec3::new(
                (self.shake_phase * 1.1).sin() * 0.25 * trauma,
                (self.shake_phase * 1.7 + 1.3).cos() * 0.20 * trauma,
                0.0,
            )
        } else {
            Vec3::ZERO
        };

        let world_offset = match self.current.mode {
            WitCameraRigMode::FirstPerson
            | WitCameraRigMode::Cockpit6Dof
            | WitCameraRigMode::ThirdPersonSpring => target_rot * (offset + shake_offset),
            WitCameraRigMode::OrbitalChase | WitCameraRigMode::SplineRail => offset + shake_offset,
        };

        let pos = target_pos + world_offset;
        (pos, target_rot, fov)
    }
}

/// Plugin registering non-rollback camera rig state and per-frame decay updates.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneCameraRigPlugin;

impl Plugin for VaneCameraRigPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HostCameraRigState>()
            .add_systems(Update, step_camera_rig_timers);
    }
}

fn step_camera_rig_timers(time: Res<Time>, mut rig: ResMut<HostCameraRigState>) {
    rig.step(time.delta_secs());
}
