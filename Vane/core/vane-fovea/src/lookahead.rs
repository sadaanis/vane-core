//! Angular velocity lookahead predictor (`100–200 ms`) for foveated streaming & VRS slews.

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Default lookahead horizon in milliseconds (`150 ms`, inside the `100–200 ms` target window).
pub const DEFAULT_LOOKAHEAD_MS: f32 = 150.0;

/// Smoothed angular-velocity tracker predicting where the camera gaze cone will point
/// `100–200 ms` in the future during rapid mouse/controller/VR camera pans (e.g., `120°/s`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraAngularPredictor {
    last_forward: Vec3,
    rotation_axis: Vec3,
    angular_speed_rad_s: f32,
    ema_alpha: f32,
    initialized: bool,
}

impl Default for CameraAngularPredictor {
    fn default() -> Self {
        Self::new(0.65)
    }
}

impl CameraAngularPredictor {
    /// Creates a predictor with exponential smoothing factor `ema_alpha` in `(0.0, 1.0]`.
    #[must_use]
    pub fn new(ema_alpha: f32) -> Self {
        Self {
            last_forward: Vec3::NEG_Z,
            rotation_axis: Vec3::Y,
            angular_speed_rad_s: 0.0,
            ema_alpha: ema_alpha.clamp(0.05, 1.0),
            initialized: false,
        }
    }

    /// Updates tracked angular velocity given the current unit forward direction and `dt_s`.
    pub fn update(&mut self, current_forward: Vec3, dt_s: f32) {
        let dir = current_forward.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return;
        }
        if !self.initialized || dt_s <= 1e-5 {
            self.last_forward = dir;
            self.initialized = true;
            return;
        }

        let dot = self.last_forward.dot(dir).clamp(-1.0, 1.0);
        let delta_angle = dot.acos();
        let axis = self.last_forward.cross(dir);
        if axis.length_squared() > 1e-10 {
            self.rotation_axis = axis.normalize();
        }
        let inst_speed = delta_angle / dt_s;
        self.angular_speed_rad_s =
            self.ema_alpha * inst_speed + (1.0 - self.ema_alpha) * self.angular_speed_rad_s;
        self.last_forward = dir;
    }

    /// Current smoothed angular velocity in radians per second.
    #[must_use]
    pub fn angular_speed_rad_s(&self) -> f32 {
        self.angular_speed_rad_s
    }

    /// Current smoothed angular velocity in degrees per second.
    #[must_use]
    pub fn angular_speed_deg_s(&self) -> f32 {
        self.angular_speed_rad_s.to_degrees()
    }

    /// Returns the predicted unit gaze vector `lookahead_ms` (clamped to `[0, 200] ms`) ahead.
    #[must_use]
    pub fn predicted_forward(&self, lookahead_ms: f32) -> Vec3 {
        let dt_ahead = lookahead_ms.clamp(0.0, 200.0) * 0.001;
        let angle = (self.angular_speed_rad_s * dt_ahead).clamp(0.0, std::f32::consts::FRAC_PI_2);
        if angle < 1e-5 {
            return self.last_forward;
        }
        let rot = glam::Quat::from_axis_angle(self.rotation_axis, angle);
        (rot * self.last_forward).normalize_or_zero()
    }
}
