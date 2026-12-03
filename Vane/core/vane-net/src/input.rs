//! `leafwing-input-manager 0.22.0` action mapping, deadzones, and normalized `vane:input` frames.

use bevy::prelude::*;
use glam::Vec2;
use leafwing_input_manager::prelude::*;
use serde::{Deserialize, Serialize};

/// Bitmask flags packed into [`NormalizedInputFrame::buttons`].
pub mod button_bits {
    /// Primary fire / attack trigger.
    pub const PRIMARY_FIRE: u32 = 1 << 0;
    /// Secondary fire / alt-fire trigger.
    pub const SECONDARY_FIRE: u32 = 1 << 1;
    /// Jump / vertical impulse.
    pub const JUMP: u32 = 1 << 2;
    /// Afterburner / sprint / boost.
    pub const BOOST: u32 = 1 << 3;
    /// World interact / use.
    pub const INTERACT: u32 = 1 << 4;
    /// 6-DoF upward strafe thruster.
    pub const STRAFE_UP: u32 = 1 << 5;
    /// 6-DoF downward strafe thruster.
    pub const STRAFE_DOWN: u32 = 1 << 6;
    /// 6-DoF Flight Assist ON/OFF toggle.
    pub const FLIGHT_ASSIST_TOGGLE: u32 = 1 << 7;
}

/// Canonical networked input actions replicated via `lightyear` + `leafwing-input-manager`.
#[derive(Actionlike, Debug, PartialEq, Eq, Clone, Copy, Hash, Reflect, Serialize, Deserialize)]
pub enum VaneAction {
    /// 2D horizontal movement / lateral & longitudinal thrust (`[-1, 1]` per axis).
    #[actionlike(DualAxis)]
    Move,
    /// 2D camera / ship pitch-yaw look delta.
    #[actionlike(DualAxis)]
    Look,
    /// Roll axis (`[-1, 1]`) for 6-DoF spaceflight.
    #[actionlike(Axis)]
    Roll,
    /// Primary weapon / tool trigger.
    PrimaryFire,
    /// Secondary weapon / tool trigger.
    SecondaryFire,
    /// Jump / thruster hop.
    Jump,
    /// Afterburner / sprint boost.
    Boost,
    /// Contextual world interact.
    Interact,
    /// Vertical strafe up.
    StrafeUp,
    /// Vertical strafe down.
    StrafeDown,
    /// Toggle Flight Assist ON/OFF.
    FlightAssistToggle,
}

/// Deterministic fixed-tick normalized input frame matching `vane:input` WIT semantics.
///
/// Fed into Wasm guest modules and recorded into [`crate::LockstepReplayJournal`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct NormalizedInputFrame {
    /// Movement / thrust stick vector in `[-1.0, 1.0]` after radial deadzone & curve shaping.
    pub move_xy: [f32; 2],
    /// Look / aim vector.
    pub look_xy: [f32; 2],
    /// Roll input in `[-1.0, 1.0]`.
    pub roll: f32,
    /// Bitmask of pressed actions (see [`button_bits`]).
    pub buttons: u32,
}

impl NormalizedInputFrame {
    /// Returns `true` if `bit` from [`button_bits`] is active.
    pub const fn is_pressed(&self, bit: u32) -> bool {
        (self.buttons & bit) != 0
    }
}

/// Applies deterministic radial deadzone and quadratic response curve to a 2D analog stick input.
pub fn apply_radial_deadzone(raw: Vec2, deadzone: f32, exponent: f32) -> Vec2 {
    let mag = raw.length();
    if !mag.is_finite() || mag <= deadzone {
        return Vec2::ZERO;
    }
    let clamped_mag = mag.min(1.0);
    let normalized = ((clamped_mag - deadzone) / (1.0 - deadzone).max(1e-4)).clamp(0.0, 1.0);
    let curved = normalized.powf(exponent.max(1.0));
    (raw / mag) * curved
}

/// Builds the default desktop keyboard + mouse + gamepad [`InputMap`] for [`VaneAction`].
pub fn default_vane_input_map() -> InputMap<VaneAction> {
    let mut map = InputMap::default();
    map.insert_dual_axis(VaneAction::Move, VirtualDPad::wasd());
    map.insert_dual_axis(VaneAction::Move, GamepadStick::LEFT);
    map.insert_dual_axis(VaneAction::Look, MouseMove::default());
    map.insert_dual_axis(VaneAction::Look, GamepadStick::RIGHT);
    map.insert_axis(
        VaneAction::Roll,
        VirtualAxis::new(KeyCode::KeyQ, KeyCode::KeyE),
    );
    map.insert(VaneAction::PrimaryFire, MouseButton::Left);
    map.insert(VaneAction::SecondaryFire, MouseButton::Right);
    map.insert(VaneAction::Jump, KeyCode::Space);
    map.insert(VaneAction::Boost, KeyCode::ShiftLeft);
    map.insert(VaneAction::Interact, KeyCode::KeyF);
    map.insert(VaneAction::StrafeUp, KeyCode::KeyR);
    map.insert(VaneAction::StrafeDown, KeyCode::ControlLeft);
    map.insert(VaneAction::FlightAssistToggle, KeyCode::KeyZ);
    map
}

/// Extracts a deterministic [`NormalizedInputFrame`] from a `leafwing` [`ActionState<VaneAction>`].
pub fn extract_normalized_input(state: &ActionState<VaneAction>) -> NormalizedInputFrame {
    let raw_move = state.clamped_axis_pair(&VaneAction::Move);
    let shaped_move = apply_radial_deadzone(raw_move, 0.12, 1.35);
    let look = state.axis_pair(&VaneAction::Look);
    let roll = state.clamped_value(&VaneAction::Roll);

    let mut buttons = 0u32;
    if state.pressed(&VaneAction::PrimaryFire) {
        buttons |= button_bits::PRIMARY_FIRE;
    }
    if state.pressed(&VaneAction::SecondaryFire) {
        buttons |= button_bits::SECONDARY_FIRE;
    }
    if state.pressed(&VaneAction::Jump) {
        buttons |= button_bits::JUMP;
    }
    if state.pressed(&VaneAction::Boost) {
        buttons |= button_bits::BOOST;
    }
    if state.pressed(&VaneAction::Interact) {
        buttons |= button_bits::INTERACT;
    }
    if state.pressed(&VaneAction::StrafeUp) {
        buttons |= button_bits::STRAFE_UP;
    }
    if state.pressed(&VaneAction::StrafeDown) {
        buttons |= button_bits::STRAFE_DOWN;
    }
    if state.just_pressed(&VaneAction::FlightAssistToggle) {
        buttons |= button_bits::FLIGHT_ASSIST_TOGGLE;
    }

    NormalizedInputFrame {
        move_xy: shaped_move.to_array(),
        look_xy: look.to_array(),
        roll,
        buttons,
    }
}
