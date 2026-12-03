//! Quota-enforced server persistence key scoping and `schema_v` migration envelope (`redb`/`fjall`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Maximum key length in bytes (`256 B`).
pub const MAX_SAVE_KEY_BYTES: usize = 256;

/// Maximum single record value length in bytes (`64 KiB`).
pub const MAX_SAVE_VALUE_BYTES: usize = 64 * 1024;

/// Default per-world persistence quota (`512 MiB`).
pub const DEFAULT_WORLD_QUOTA_BYTES: u64 = 512 * 1024 * 1024;

/// Errors returned when validating save keys or values.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SaveKeyError {
    /// World identifier or key is empty.
    #[error("save key component must not be empty")]
    EmptyComponent,
    /// Key exceeds `256 B`.
    #[error("save key length {0} exceeds max {MAX_SAVE_KEY_BYTES} bytes")]
    KeyTooLarge(usize),
    /// Value exceeds `64 KiB`.
    #[error("save value length {0} exceeds max {MAX_SAVE_VALUE_BYTES} bytes")]
    ValueTooLarge(usize),
    /// Encoded value envelope is truncated or corrupt.
    #[error("invalid save value envelope")]
    CorruptEnvelope,
}

/// Logical scope separating global world records from per-player progression records.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SaveScope {
    /// Shared world-level persistent state.
    Global,
    /// Per-player state keyed by verified user/account ID.
    Player(String),
}

impl SaveScope {
    /// Returns the deterministic scope tag string.
    pub fn as_tag(&self) -> String {
        match self {
            Self::Global => "global".to_owned(),
            Self::Player(id) => format!("player:{id}"),
        }
    }
}

/// Scoped persistence key `(world_id, scope_tag, key_bytes)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SaveRecordKey {
    /// World `UUIDv7` namespace.
    pub world_id: String,
    /// Logical scope (`Global` or `Player`).
    pub scope: SaveScope,
    /// Application key bytes (`<= 256 B`).
    pub key: Vec<u8>,
}

impl SaveRecordKey {
    /// Constructs a validated [`SaveRecordKey`].
    ///
    /// # Errors
    /// Returns [`SaveKeyError`] if any field is empty or `key` exceeds `256 B`.
    pub fn try_new(
        world_id: impl Into<String>,
        scope: SaveScope,
        key: impl Into<Vec<u8>>,
    ) -> Result<Self, SaveKeyError> {
        let world_id = world_id.into();
        let key = key.into();
        if world_id.is_empty() || key.is_empty() {
            return Err(SaveKeyError::EmptyComponent);
        }
        if key.len() > MAX_SAVE_KEY_BYTES {
            return Err(SaveKeyError::KeyTooLarge(key.len()));
        }
        Ok(Self {
            world_id,
            scope,
            key,
        })
    }

    /// Encodes the composite storage key deterministically for B+tree / LSM lexicographic ordering.
    pub fn encode_composite(&self) -> Vec<u8> {
        let scope_tag = self.scope.as_tag();
        let mut out =
            Vec::with_capacity(self.world_id.len() + scope_tag.len() + self.key.len() + 2);
        out.extend_from_slice(self.world_id.as_bytes());
        out.push(0x00);
        out.extend_from_slice(scope_tag.as_bytes());
        out.push(0x00);
        out.extend_from_slice(&self.key);
        out
    }
}

/// Stored value wrapped with a 4-byte `schema_v` migration prefix (`"SV"` + `u32` little-endian).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveValueEnvelope {
    /// Creator-defined migration schema version.
    pub schema_v: u32,
    /// Raw payload bytes (`<= 64 KiB`).
    pub payload: Vec<u8>,
}

impl SaveValueEnvelope {
    const MAGIC: [u8; 2] = *b"SV";

    /// Constructs a validated [`SaveValueEnvelope`].
    ///
    /// # Errors
    /// Returns [`SaveKeyError::ValueTooLarge`] if `payload.len() > MAX_SAVE_VALUE_BYTES`.
    pub fn try_new(schema_v: u32, payload: Vec<u8>) -> Result<Self, SaveKeyError> {
        if payload.len() > MAX_SAVE_VALUE_BYTES {
            return Err(SaveKeyError::ValueTooLarge(payload.len()));
        }
        Ok(Self { schema_v, payload })
    }

    /// Serializes the envelope with the `schema_v` migration prefix.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(6 + self.payload.len());
        out.extend_from_slice(&Self::MAGIC);
        out.extend_from_slice(&self.schema_v.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    /// Decodes a `schema_v`-prefixed value envelope from storage bytes.
    ///
    /// # Errors
    /// Returns [`SaveKeyError::CorruptEnvelope`] if the magic header or length is invalid.
    pub fn decode(bytes: &[u8]) -> Result<Self, SaveKeyError> {
        if bytes.len() < 6 || bytes[0..2] != Self::MAGIC {
            return Err(SaveKeyError::CorruptEnvelope);
        }
        let schema_v = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
        let payload = bytes[6..].to_vec();
        Self::try_new(schema_v, payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_envelope_and_key_roundtrip() {
        let key = SaveRecordKey::try_new(
            "world-1",
            SaveScope::Player("usr_42".to_owned()),
            b"ship_loadout".to_vec(),
        )
        .unwrap();
        let encoded_key = key.encode_composite();
        assert!(encoded_key.starts_with(b"world-1\0player:usr_42\0ship_loadout"));

        let env = SaveValueEnvelope::try_new(3, b"viper-mk2".to_vec()).unwrap();
        let decoded = SaveValueEnvelope::decode(&env.encode()).unwrap();
        assert_eq!(decoded.schema_v, 3);
        assert_eq!(decoded.payload, b"viper-mk2");
    }
}
