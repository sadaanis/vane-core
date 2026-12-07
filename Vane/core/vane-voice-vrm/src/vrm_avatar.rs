//! `bevy_vrm1 0.11.1` cross-game VRM 1.0 humanoid avatar binding & spatial voice mouth offset.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

/// Cross-game VRM 1.0 humanoid rig binding synchronized with `starter-kit/humanoid_vrm`.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VrmAvatarBinding {
    /// Portable avatar BLAKE3 CAS digest (`https://vane.sadaani.com/cas/<hash>`).
    pub avatar_cas_hash: AssetHash,
    /// Human-readable avatar display label.
    pub display_name: String,
    /// Mouth/head emitter offset in meters above entity root (`~1.62 m` default).
    pub mouth_local_offset: Vec3,
    /// Maximum audible proximity voice distance in meters (`32 m` default).
    pub max_voice_range_m: f32,
}

impl Default for VrmAvatarBinding {
    fn default() -> Self {
        Self {
            avatar_cas_hash: AssetHash::hash_bytes(b"vane-default-vrm1-avatar"),
            display_name: "Vane Humanoid VRM".to_owned(),
            mouth_local_offset: Vec3::new(0.0, 1.62, 0.08),
            max_voice_range_m: 32.0,
        }
    }
}

/// Computes the world-space mouth emitter position for proximity voice attenuation & Steam Audio.
#[must_use]
pub fn world_mouth_position(root_transform: &GlobalTransform, avatar: &VrmAvatarBinding) -> Vec3 {
    root_transform.transform_point(avatar.mouth_local_offset)
}

/// Marker resource confirming `bevy_vrm1 0.11.1` avatar pipeline state (`full` vs `headless`).
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub struct VrmRuntimeStatus {
    /// True when full `bevy_vrm1::prelude::{VrmPlugin, VrmaPlugin}` render/asset plugins are loaded.
    pub vrm1_render_active: bool,
}
