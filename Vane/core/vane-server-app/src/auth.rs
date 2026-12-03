//! Dedicated server player authentication gate supporting both:
//! - [`ServerAuthMode::Biscuit`]: 100% offline Ed25519 + Datalog Biscuit verification in
//!   microseconds (`< 50 µs`) with zero network calls to `vane.sadaani.com`.
//! - [`ServerAuthMode::None`]: Zero-internet local Studio / LAN join mode.

use std::sync::Arc;

use vane_protocol::{
    AuthError, OfflineBiscuitVerifier, VaneWellKnownKeys, VerifiedIdentity, current_unix_secs,
};

use crate::blocklist::SafetyBlocklistStore;

/// Authentication policy configured on a dedicated Vane server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerAuthMode {
    /// Production mode: require a valid Ed25519 Biscuit bound to the connecting `iroh` `EndpointId`.
    Biscuit,
    /// Local Studio / LAN mode (`auth = "none"`): admit peers with zero internet or Biscuit token.
    None,
}

/// Dedicated server admission authenticator combining [`OfflineBiscuitVerifier`] and
/// [`SafetyBlocklistStore`].
#[derive(Debug)]
pub struct ServerAuthenticator {
    mode: ServerAuthMode,
    verifier: Option<OfflineBiscuitVerifier>,
    blocklist: Arc<SafetyBlocklistStore>,
}

impl ServerAuthenticator {
    /// Creates an offline Biscuit authenticator backed by `well_known` root keys and `blocklist`.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if any root key in `well_known` is invalid.
    pub fn biscuit(
        well_known: &VaneWellKnownKeys,
        blocklist: Arc<SafetyBlocklistStore>,
    ) -> Result<Self, AuthError> {
        let verifier = OfflineBiscuitVerifier::from_well_known(well_known)?;
        Ok(Self {
            mode: ServerAuthMode::Biscuit,
            verifier: Some(verifier),
            blocklist,
        })
    }

    /// Creates a zero-internet LAN / Studio authenticator (`auth = "none"`).
    pub fn lan_none(blocklist: Arc<SafetyBlocklistStore>) -> Self {
        Self {
            mode: ServerAuthMode::None,
            verifier: None,
            blocklist,
        }
    }

    /// Returns the active [`ServerAuthMode`].
    pub const fn mode(&self) -> ServerAuthMode {
        self.mode
    }

    /// Authenticates an incoming peer connection completely offline using the current system clock.
    ///
    /// # Errors
    /// Returns [`AuthError`] if `mode == ServerAuthMode::Biscuit` and the token is missing,
    /// forged, expired, bound to a different `EndpointId`, or owned by a globally banned user.
    pub fn authenticate_peer(
        &self,
        peer_endpoint_id_hex: &str,
        biscuit_token_b64: Option<&str>,
    ) -> Result<VerifiedIdentity, AuthError> {
        self.authenticate_peer_at(peer_endpoint_id_hex, biscuit_token_b64, current_unix_secs())
    }

    /// Deterministic timestamp variant of [`Self::authenticate_peer`] for reproducible tests.
    ///
    /// # Errors
    /// Returns [`AuthError`] on missing/forged/expired/mismatched/banned Biscuit tokens.
    pub fn authenticate_peer_at(
        &self,
        peer_endpoint_id_hex: &str,
        biscuit_token_b64: Option<&str>,
        now_unix: u64,
    ) -> Result<VerifiedIdentity, AuthError> {
        match self.mode {
            ServerAuthMode::None => Ok(VerifiedIdentity {
                user_id: format!(
                    "lan_{}",
                    &peer_endpoint_id_hex[..peer_endpoint_id_hex.len().min(12)]
                ),
                endpoint_id: peer_endpoint_id_hex.to_ascii_lowercase(),
                roles: vec!["player".to_owned()],
                expires_at_unix: i64::MAX,
            }),
            ServerAuthMode::Biscuit => {
                let token = biscuit_token_b64.ok_or_else(|| {
                    AuthError::InvalidToken(
                        "missing biscuit token for authenticated server".to_owned(),
                    )
                })?;
                let verifier = self.verifier.as_ref().ok_or_else(|| {
                    AuthError::InvalidKey("biscuit verifier not configured".to_owned())
                })?;
                let banned = self.blocklist.banned_users_snapshot();
                verifier.verify_offline(token, peer_endpoint_id_hex, "player", now_unix, &banned)
            }
        }
    }
}
