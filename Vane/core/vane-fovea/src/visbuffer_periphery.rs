//! Visibility-buffer peripheral shading descriptor & packed triangle/meshlet tag utilities.

use serde::{Deserialize, Serialize};

/// Configuration for peripheral visibility-buffer resolve outside the foveal inset.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VisBufferPeripheryConfig {
    /// Coarse screen resolution divisor outside the `20°` cone (`2` -> `2x2` tiles).
    pub periphery_scale: u32,
    /// Cosine threshold `cos(20°)` separating `1x1` foveal shading from visibility periphery.
    pub foveal_cos_threshold: f32,
}

impl Default for VisBufferPeripheryConfig {
    fn default() -> Self {
        Self {
            periphery_scale: 2,
            foveal_cos_threshold: 20.0_f32.to_radians().cos(),
        }
    }
}

/// Packs `(meshlet_id, tri_local_id)` (`tri_local_id <= 255`, supporting 124-tri meshlets) into a
/// single `u32` visibility-buffer ID (`0` reserved for background sky).
#[must_use]
pub const fn pack_visbuffer_tag(meshlet_id: u32, tri_local_id: u8) -> u32 {
    ((meshlet_id.saturating_add(1)) << 8) | (tri_local_id as u32)
}

/// Unpacks a `u32` visibility-buffer tag into `(meshlet_id, tri_local_id)` (`None` for sky `0`).
#[must_use]
pub const fn unpack_visbuffer_tag(packed: u32) -> Option<(u32, u8)> {
    if packed == 0 {
        return None;
    }
    let meshlet_id = (packed >> 8).saturating_sub(1);
    #[allow(clippy::cast_possible_truncation)]
    let tri_local_id = (packed & 0xFF) as u8;
    Some((meshlet_id, tri_local_id))
}
