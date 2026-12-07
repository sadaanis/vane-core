//! Project Vane Spatial Voice & VRM 1.0 Cross-Game Avatars (`vane-voice-vrm`).
//!
//! Pipeline:
//! `48 kHz cpal input` -> `nnnoiseless 0.5.2 RNNoise + GRU VAD` -> `opus-rs 0.1.42 20 ms VoIP` ->
//! unreliable QUIC [`VoiceDatagram`] -> [`compute_spatial_voice_attenuation`] -> `vane-audio`, paired
//! with `bevy_vrm1 0.11.1` [`VrmAvatarBinding`] mouth emitters.

pub mod voice_capture;
pub mod voice_codec;
pub mod vrm_avatar;

use bevy::prelude::*;
use bevy_vrm1::prelude::{VrmPlugin, VrmaPlugin};
use thiserror::Error;

pub use voice_capture::{
    ProcessedVoiceFrame, RNNOISE_FRAME_SAMPLES, VOICE_PACKET_SAMPLES, VoiceFrameProcessor,
    VoiceGateConfig, VoiceInputDeviceInfo, probe_voice_input_devices,
};
pub use voice_codec::{
    SpatialVoiceAttenuation, VoiceDatagram, VoicePacketCodec, compute_spatial_voice_attenuation,
};
pub use vrm_avatar::{VrmAvatarBinding, VrmRuntimeStatus, world_mouth_position};

/// Errors raised by `vane-voice-vrm` audio capture or Opus voice codec stages.
#[derive(Debug, Error)]
pub enum VoiceVrmError {
    /// Pure-Rust Opus `VoIP` encode/decode error.
    #[error("voice codec error: {0}")]
    Codec(String),
}

/// Bevy `0.20` plugin registering spatial voice state and `bevy_vrm1 0.11.1` avatar runtime.
#[derive(Debug, Clone, Copy, Default)]
pub struct VaneVoiceVrmPlugin {
    /// When `true`, mounts full `bevy_vrm1::{VrmPlugin, VrmaPlugin}` (requires `AssetPlugin` + `PbrPlugin`).
    pub mount_vrm1_plugins: bool,
}

impl VaneVoiceVrmPlugin {
    /// Full client preset mounting `bevy_vrm1` render/animation/spring-bone plugins.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            mount_vrm1_plugins: true,
        }
    }

    /// Headless ECS-only preset for servers or automated tests without GPU render pipeline.
    #[must_use]
    pub const fn headless() -> Self {
        Self {
            mount_vrm1_plugins: false,
        }
    }
}

impl Plugin for VaneVoiceVrmPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(VrmRuntimeStatus {
            vrm1_render_active: self.mount_vrm1_plugins,
        });
        if self.mount_vrm1_plugins {
            app.add_plugins((VrmPlugin, VrmaPlugin));
        }
    }
}
