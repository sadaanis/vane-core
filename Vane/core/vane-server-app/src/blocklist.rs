//! Offline Ed25519-verified safety blocklist cache (`GET /v1/safety/blocklist`) for dedicated
//! servers.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::RwLock;

use ed25519_dalek::VerifyingKey;
use vane_protocol::{
    AssetHash, AuthError, SafetyBlocklistPayload, SignedSafetyBlocklist, VaneWellKnownKeys,
    decode_hex_32,
};

/// Thread-safe store of the latest verified [`SafetyBlocklistPayload`] and root Ed25519 keys.
#[derive(Debug, Default)]
pub struct SafetyBlocklistStore {
    root_keys: RwLock<BTreeMap<u32, VerifyingKey>>,
    current: RwLock<SafetyBlocklistPayload>,
    etag: RwLock<Option<String>>,
}

impl SafetyBlocklistStore {
    /// Initializes a [`SafetyBlocklistStore`] trusting the Ed25519 root keys in `well_known`.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if any public key hex string is malformed.
    pub fn from_well_known(well_known: &VaneWellKnownKeys) -> Result<Self, AuthError> {
        let mut keys = BTreeMap::new();
        for entry in &well_known.keys {
            let bytes = decode_hex_32(&entry.public_key_hex)?;
            let vk = VerifyingKey::from_bytes(&bytes)
                .map_err(|e| AuthError::InvalidKey(format!("root verifying key: {e}")))?;
            keys.insert(entry.kid, vk);
        }
        Ok(Self {
            root_keys: RwLock::new(keys),
            current: RwLock::new(SafetyBlocklistPayload::default()),
            etag: RwLock::new(None),
        })
    }

    /// Cryptographically verifies `signed` against the trusted root key for `signed.kid` and
    /// atomically replaces the active blocklist if `signed.payload.revision` is newer or equal.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if `kid` is unknown or [`AuthError::InvalidSignature`] if
    /// the Ed25519 signature fails verification.
    pub fn apply_signed_update(
        &self,
        signed: &SignedSafetyBlocklist,
        etag: Option<String>,
    ) -> Result<(), AuthError> {
        let vk = {
            let guard = self
                .root_keys
                .read()
                .map_err(|_| AuthError::InvalidKey("root_keys lock poisoned".to_owned()))?;
            *guard.get(&signed.kid).ok_or_else(|| {
                AuthError::InvalidKey(format!("unknown safety key kid {}", signed.kid))
            })?
        };

        signed.verify(&vk)?;

        if let Ok(mut cur) = self.current.write()
            && signed.payload.revision >= cur.revision
        {
            *cur = signed.payload.clone();
        }
        if let Ok(mut tag_guard) = self.etag.write() {
            *tag_guard = etag;
        }
        Ok(())
    }

    /// Returns a cloned set of currently banned user IDs for Biscuit Datalog evaluation.
    pub fn banned_users_snapshot(&self) -> BTreeSet<String> {
        self.current
            .read()
            .map_or_else(|_| BTreeSet::new(), |g| g.banned_users.clone())
    }

    /// Returns `true` if `user_id` is on the signed global ban list.
    pub fn is_user_banned(&self, user_id: &str) -> bool {
        self.current
            .read()
            .is_ok_and(|g| g.banned_users.contains(user_id))
    }

    /// Returns `true` if dedicated server `endpoint_id` has been delisted.
    pub fn is_server_delisted(&self, endpoint_id: &str) -> bool {
        let normalized = endpoint_id.to_ascii_lowercase();
        self.current
            .read()
            .is_ok_and(|g| g.delisted_servers.contains(&normalized))
    }

    /// Returns `true` if BLAKE3 blob `hash` is blocked (DMCA / malicious payload).
    pub fn is_blob_blocked(&self, hash: AssetHash) -> bool {
        self.current
            .read()
            .is_ok_and(|g| g.blocked_blobs.contains(&hash))
    }

    /// Returns the last observed HTTP `ETag` for conditional `If-None-Match` polling.
    pub fn current_etag(&self) -> Option<String> {
        self.etag.read().ok().and_then(|g| g.clone())
    }
}
