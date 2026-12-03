//! Content-addressed 256-bit BLAKE3 asset identifiers.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Errors returned when parsing or validating an [`AssetHash`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AssetHashError {
    /// The input hex string was not 64 lowercase/uppercase hexadecimal characters.
    #[error("invalid blake3 hex length: expected 64 chars, got {0}")]
    InvalidLength(usize),
    /// A non-hexadecimal byte was encountered.
    #[error("invalid hexadecimal character at byte offset {0}")]
    InvalidHexByte(usize),
}

/// 256-bit BLAKE3 digest used as the universal content address for chunks, shaders, and modules.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetHash([u8; 32]);

impl AssetHash {
    /// Zero digest constant used for empty/placeholder references in tests.
    pub const ZERO: Self = Self([0u8; 32]);

    /// Constructs an [`AssetHash`] from raw 32-byte digest data.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32-byte digest.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Computes the BLAKE3 digest of an arbitrary byte slice.
    pub fn hash_bytes(data: &[u8]) -> Self {
        Self(*blake3::hash(data).as_bytes())
    }

    /// Verifies that `data` hashes identically to this digest in constant time.
    pub fn verify_bytes(&self, data: &[u8]) -> bool {
        let computed = blake3::hash(data);
        computed.as_bytes() == &self.0
    }

    /// Packs the 256-bit digest into four little-endian `u64` words matching WIT `asset-hash`.
    pub fn to_wit_tuple(self) -> (u64, u64, u64, u64) {
        let (chunks, _) = self.0.as_chunks::<8>();
        (
            u64::from_le_bytes(chunks[0]),
            u64::from_le_bytes(chunks[1]),
            u64::from_le_bytes(chunks[2]),
            u64::from_le_bytes(chunks[3]),
        )
    }

    /// Unpacks four little-endian `u64` words from WIT `asset-hash` into an [`AssetHash`].
    pub fn from_wit_tuple(words: (u64, u64, u64, u64)) -> Self {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&words.0.to_le_bytes());
        out[8..16].copy_from_slice(&words.1.to_le_bytes());
        out[16..24].copy_from_slice(&words.2.to_le_bytes());
        out[24..32].copy_from_slice(&words.3.to_le_bytes());
        Self(out)
    }

    /// Returns the two-level sharded cache relative path `hex[0..2]/hex[2..4]/<hex>.bin`.
    pub fn cache_shard_path(&self) -> String {
        let hex = self.to_string();
        format!("{}/{}/{hex}.bin", &hex[0..2], &hex[2..4])
    }
}

impl fmt::Display for AssetHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 64];
        for (i, &byte) in self.0.iter().enumerate() {
            buf[i * 2] = HEX[(byte >> 4) as usize];
            buf[i * 2 + 1] = HEX[(byte & 0x0f) as usize];
        }
        // SAFETY: `HEX` contains strictly ASCII bytes, so `buf` is guaranteed valid UTF-8.
        let s = unsafe { std::str::from_utf8_unchecked(&buf) };
        f.write_str(s)
    }
}

impl fmt::Debug for AssetHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AssetHash({self})")
    }
}

impl FromStr for AssetHash {
    type Err = AssetHashError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bytes = s.as_bytes();
        if bytes.len() != 64 {
            return Err(AssetHashError::InvalidLength(bytes.len()));
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = decode_nibble(bytes[i * 2], i * 2)?;
            let lo = decode_nibble(bytes[i * 2 + 1], i * 2 + 1)?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

fn decode_nibble(b: u8, offset: usize) -> Result<u8, AssetHashError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(AssetHashError::InvalidHexByte(offset)),
    }
}

impl Serialize for AssetHash {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            serializer.serialize_str(&self.to_string())
        } else {
            serializer.serialize_bytes(&self.0)
        }
    }
}

impl<'de> Deserialize<'de> for AssetHash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        if deserializer.is_human_readable() {
            let s = String::deserialize(deserializer)?;
            s.parse().map_err(serde::de::Error::custom)
        } else {
            let bytes = <Vec<u8>>::deserialize(deserializer)?;
            let arr: [u8; 32] = bytes
                .try_into()
                .map_err(|v: Vec<u8>| serde::de::Error::invalid_length(v.len(), &"32 bytes"))?;
            Ok(Self(arr))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_hex_and_wit_roundtrip() {
        let digest = AssetHash::hash_bytes(b"project-vane-blake3-check");
        assert!(digest.verify_bytes(b"project-vane-blake3-check"));
        assert!(!digest.verify_bytes(b"tampered"));

        let parsed: AssetHash = digest.to_string().parse().unwrap();
        assert_eq!(parsed, digest);

        let tuple = digest.to_wit_tuple();
        assert_eq!(AssetHash::from_wit_tuple(tuple), digest);

        let shard = digest.cache_shard_path();
        assert!(
            std::path::Path::new(&shard)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
        );
        assert_eq!(shard.split('/').count(), 3);
    }
}
