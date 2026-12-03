//! 16-bit protocol magic and version handshake for client/server wire compatibility.

use semver::Version;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical 16-bit wire magic header (`"VN"` in big-endian ASCII).
pub const PROTOCOL_MAGIC: u16 = 0x564E;

/// Current wire protocol version (major bump breaks compatibility).
pub const PROTOCOL_VERSION: u16 = 1;

/// Errors returned when validating a peer's protocol handshake.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtocolHandshakeError {
    /// The remote peer did not present Project Vane's 16-bit magic header.
    #[error("invalid protocol magic: expected 0x{PROTOCOL_MAGIC:04X}, got 0x{0:04X}")]
    InvalidMagic(u16),
    /// Wire protocol version does not match; prompt user to update client or server.
    #[error(
        "incompatible protocol version: local v{local}, remote v{remote} (please update client/server)"
    )]
    IncompatibleProtocol {
        /// Local wire protocol version.
        local: u16,
        /// Remote wire protocol version.
        remote: u16,
    },
    /// Remote engine version is older than the minimum required by the server/world.
    #[error("engine version {peer} is below minimum required {required}")]
    EngineVersionTooOld {
        /// Peer engine `SemVer`.
        peer: String,
        /// Minimum required engine `SemVer`.
        required: String,
    },
}

/// Wire handshake exchanged on connection establishment prior to gameplay ticks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolHandshake {
    /// Must equal [`PROTOCOL_MAGIC`] (`0x564E`).
    pub magic: u16,
    /// Must match [`PROTOCOL_VERSION`].
    pub protocol_version: u16,
    /// Sender's engine release `SemVer`.
    pub engine_version: Version,
    /// Canonical WIT contract version supported (e.g. `"vane:game@0.1.0"`).
    pub wit_contract: String,
}

impl ProtocolHandshake {
    /// Creates a handshake advertising the current protocol magic and version.
    pub fn current(engine_version: Version) -> Self {
        Self {
            magic: PROTOCOL_MAGIC,
            protocol_version: PROTOCOL_VERSION,
            engine_version,
            wit_contract: "vane:game@0.1.0".to_owned(),
        }
    }

    /// Validates an incoming remote handshake against the minimum required engine `SemVer`.
    ///
    /// # Errors
    /// Returns [`ProtocolHandshakeError`] on magic mismatch, incompatible wire version,
    /// or an engine version older than `min_engine_version`.
    pub fn validate(&self, min_engine_version: &Version) -> Result<(), ProtocolHandshakeError> {
        if self.magic != PROTOCOL_MAGIC {
            return Err(ProtocolHandshakeError::InvalidMagic(self.magic));
        }
        if self.protocol_version != PROTOCOL_VERSION {
            return Err(ProtocolHandshakeError::IncompatibleProtocol {
                local: PROTOCOL_VERSION,
                remote: self.protocol_version,
            });
        }
        if &self.engine_version < min_engine_version {
            return Err(ProtocolHandshakeError::EngineVersionTooOld {
                peer: self.engine_version.to_string(),
                required: min_engine_version.to_string(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handshake_validation_rejects_bad_magic_and_version() {
        let min = Version::parse("0.1.0-alpha.1").unwrap();
        let valid = ProtocolHandshake::current(Version::parse("0.1.0-alpha.1").unwrap());
        assert_eq!(valid.validate(&min), Ok(()));

        let mut bad_magic = valid.clone();
        bad_magic.magic = 0xDEAD;
        assert_eq!(
            bad_magic.validate(&min),
            Err(ProtocolHandshakeError::InvalidMagic(0xDEAD))
        );

        let mut bad_proto = valid;
        bad_proto.protocol_version = 99;
        assert_eq!(
            bad_proto.validate(&min),
            Err(ProtocolHandshakeError::IncompatibleProtocol {
                local: PROTOCOL_VERSION,
                remote: 99
            })
        );
    }
}
