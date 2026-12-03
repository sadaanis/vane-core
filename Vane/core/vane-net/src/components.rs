//! Host-replicated compile-time components and Lightyear `0.31.0` protocol registration.

use bevy::prelude::*;
use lightyear::prelude::*;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use vane_physics::{VaneTransform, VaneVelocity};

use crate::NetError;
use crate::input::VaneAction;

/// Hard per-entity ceiling for opaque Wasm guest rollback bytes (`16 KiB`).
pub const MAX_GUEST_STATE_BYTES: usize = 16 * 1024;

/// Static/replicated identity metadata for a networked entity owned by a world.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VaneEntityMeta {
    /// Deterministic logical entity identifier shared between server, clients, and Wasm guests.
    pub logical_id: u64,
    /// BLAKE3 content hash of the entity archetype/prefab manifest.
    pub archetype_hash: [u8; 32],
    /// Numeric owner peer identifier (`0` for world/server-owned entities).
    pub owner_peer: u64,
}

/// Compact opaque per-entity guest rollback state bag (`256 B` inline, hard-capped at `16 KiB`).
///
/// Replicated by the host alongside [`VaneTransform`] and [`VaneVelocity`] so client-side
/// misprediction rollback can restore arbitrary MoonBit/Rust Wasm gameplay state (shields,
/// weapon cooldowns, boost capacitor, ability timers) without host reflection over guest memory.
#[derive(Component, Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GuestStateBag(pub SmallVec<[u8; 256]>);

impl GuestStateBag {
    /// Constructs a validated [`GuestStateBag`] enforcing `bytes.len() <= MAX_GUEST_STATE_BYTES`.
    ///
    /// # Errors
    /// Returns [`NetError::GuestStateCapExceeded`] if `bytes.len() > MAX_GUEST_STATE_BYTES`.
    pub fn try_from_slice(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.len() > MAX_GUEST_STATE_BYTES {
            return Err(NetError::GuestStateCapExceeded {
                actual: bytes.len(),
                max: MAX_GUEST_STATE_BYTES,
            });
        }
        Ok(Self(SmallVec::from_slice(bytes)))
    }

    /// Returns the raw guest rollback bytes.
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    /// Host-side XOR + LZ4 byte-diff compression against the previous confirmed snapshot `prev`.
    ///
    /// Unchanged bytes XOR to `0x00` runs which LZ4 compresses down to a few bytes on the wire.
    pub fn encode_diff(&self, prev: &[u8]) -> Vec<u8> {
        let new_len = self.0.len();
        let mut xor_buf = Vec::with_capacity(new_len);
        for (idx, &byte) in self.0.iter().enumerate() {
            let old = prev.get(idx).copied().unwrap_or(0);
            xor_buf.push(byte ^ old);
        }
        lz4_flex::compress_prepend_size(&xor_buf)
    }

    /// Reconstructs a [`GuestStateBag`] by applying an XOR + LZ4 diff onto `prev`.
    ///
    /// # Errors
    /// Returns [`NetError::Codec`] if LZ4 decompression fails, or [`NetError::GuestStateCapExceeded`]
    /// if the decompressed payload exceeds [`MAX_GUEST_STATE_BYTES`].
    pub fn apply_diff(prev: &[u8], diff: &[u8]) -> Result<Self, NetError> {
        let xor_buf = lz4_flex::decompress_size_prepended(diff)
            .map_err(|err| NetError::Codec(format!("guest state lz4 decode failed: {err}")))?;
        if xor_buf.len() > MAX_GUEST_STATE_BYTES {
            return Err(NetError::GuestStateCapExceeded {
                actual: xor_buf.len(),
                max: MAX_GUEST_STATE_BYTES,
            });
        }
        let mut out = SmallVec::with_capacity(xor_buf.len());
        for (idx, x) in xor_buf.into_iter().enumerate() {
            let old = prev.get(idx).copied().unwrap_or(0);
            out.push(x ^ old);
        }
        Ok(Self(out))
    }
}

/// Shared Bevy plugin registering Project Vane's compile-time replicated & predicted components
/// and `leafwing-input-manager` [`VaneAction`] input replication with Lightyear `0.31.0`.
#[derive(Debug, Clone, Copy, Default)]
pub struct VaneProtocolPlugin;

impl Plugin for VaneProtocolPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(lightyear::prelude::input::leafwing::InputPlugin::<VaneAction>::default());
        app.component::<VaneEntityMeta>().replicate();
        app.component::<VaneTransform>().replicate().predict();
        app.component::<VaneVelocity>().replicate().predict();
        app.component::<GuestStateBag>().replicate().predict();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_state_bag_xor_lz4_diff_roundtrip_and_cap() {
        let mut prev_bytes = vec![0xAAu8; 512];
        prev_bytes[16] = 0x01;
        let mut next_bytes = prev_bytes.clone();
        next_bytes[16] = 0x02;
        next_bytes[200] = 0x7F;

        let bag = GuestStateBag::try_from_slice(&next_bytes).expect("valid bag");
        let diff = bag.encode_diff(&prev_bytes);
        assert!(
            diff.len() < 40,
            "sparse 2-byte mutation over 512 B must compress tightly (got {} bytes)",
            diff.len()
        );

        let restored = GuestStateBag::apply_diff(&prev_bytes, &diff).expect("decode diff");
        assert_eq!(restored.as_slice(), next_bytes.as_slice());

        let oversized = vec![0u8; MAX_GUEST_STATE_BYTES + 1];
        assert!(matches!(
            GuestStateBag::try_from_slice(&oversized),
            Err(NetError::GuestStateCapExceeded { .. })
        ));
    }
}
