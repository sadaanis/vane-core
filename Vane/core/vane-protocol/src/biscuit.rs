//! Offline Ed25519 `biscuit-auth 6.0.0` Datalog identity tokens, key-rotation discovery
//! (`/.well-known/vane-keys.json`), Ed25519-signed safety blocklists (`/v1/safety/blocklist`),
//! and Ed25519-signed server heartbeats (`/v1/servers/heartbeat`).
//!
//! Dedicated game servers verify player Biscuits **100% offline in microseconds** with zero
//! round-trips to `vane.sadaani.com`, cryptographically binding every token to the connecting
//! peer's `iroh` `EndpointId`, enforcing 15-minute TTL expiration, and applying local signed
//! global-ban Datalog rules (`deny if user($u), global_ban($u)`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use biscuit_auth::builder::{AuthorizerBuilder, Term};
use biscuit_auth::{Algorithm, Biscuit, KeyPair, PrivateKey, PublicKey};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::AssetHash;

/// Default Biscuit identity token lifetime (`15 minutes`).
pub const DEFAULT_BISCUIT_TTL_SECS: u64 = 15 * 60;

/// Canonical Ed25519 key descriptor published at `GET /.well-known/vane-keys.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiscuitRootKeyInfo {
    /// Numeric key rotation identifier embedded in Biscuit `root_key_id`.
    pub kid: u32,
    /// Cryptographic algorithm (`"Ed25519"`).
    pub alg: String,
    /// Lowercase 64-character hex-encoded 32-byte Ed25519 public key.
    pub public_key_hex: String,
    /// Lifecycle status (`"active"` or `"retiring"`).
    pub status: String,
    /// Key issuance timestamp (Unix epoch seconds).
    pub created_at_unix: u64,
}

/// Root key discovery document served at `GET https://vane.sadaani.com/.well-known/vane-keys.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaneWellKnownKeys {
    /// Canonical issuer origin (`"https://vane.sadaani.com"`).
    pub issuer: String,
    /// Active and retiring Ed25519 root public keys for offline Biscuit & safety-feed verification.
    pub keys: Vec<BiscuitRootKeyInfo>,
}

/// Relay discovery document served at `GET https://vane.sadaani.com/.well-known/iroh-relay`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaneRelayDiscovery {
    /// Primary tick-only `iroh-relay` HTTPS/UDP URL (e.g. `"https://relay.vane.sadaani.com"`).
    pub relay_url: String,
    /// Per-peer relay throughput ceiling enforced by the relay (`256 KiB/s`).
    pub max_peer_bytes_per_sec: u64,
    /// Explicit notice that bulk `iroh-blobs` ALPN traffic is rejected on the relay.
    pub blocks_bulk_blobs_alpn: bool,
}

/// Errors produced during Biscuit issuance, offline Datalog verification, or safety feed checks.
#[derive(Debug, Error)]
pub enum AuthError {
    /// Invalid Ed25519 key material or hex encoding.
    #[error("invalid ed25519 key material: {0}")]
    InvalidKey(String),
    /// Biscuit token construction or serialization failed.
    #[error("biscuit issuance error: {0}")]
    Issuance(String),
    /// Biscuit signature or parsing failed (forged, malformed, or unknown `kid`).
    #[error("biscuit verification failed: {0}")]
    InvalidToken(String),
    /// Datalog policy rejected the token (expired, mismatched `EndpointId`, banned user, or missing role).
    #[error("biscuit authorization denied: {0}")]
    Unauthorized(String),
    /// Signed blocklist or heartbeat failed Ed25519 cryptographic verification.
    #[error("invalid ed25519 signature: {0}")]
    InvalidSignature(String),
    /// Canonical CBOR serialization failure.
    #[error("canonical encoding error: {0}")]
    Encoding(String),
}

/// Verified player identity extracted from an offline-validated Biscuit token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedIdentity {
    /// Unique account identifier (e.g. `"usr_..."`).
    pub user_id: String,
    /// Lowercase hex `iroh` `EndpointId` cryptographically bound to this Biscuit.
    pub endpoint_id: String,
    /// Granted platform roles (e.g. `["player"]`).
    pub roles: Vec<String>,
    /// Token expiration timestamp (Unix seconds).
    pub expires_at_unix: i64,
}

/// Ed25519 Biscuit root issuer used by the Control Plane (`vane.sadaani.com/v1/auth/*`).
pub struct BiscuitIssuer {
    kid: u32,
    signing_key: SigningKey,
    biscuit_keypair: KeyPair,
    created_at_unix: u64,
}

impl std::fmt::Debug for BiscuitIssuer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BiscuitIssuer")
            .field("kid", &self.kid)
            .field("public_key_hex", &self.public_key_hex())
            .finish_non_exhaustive()
    }
}

impl BiscuitIssuer {
    /// Constructs a [`BiscuitIssuer`] from a 32-byte Ed25519 secret seed and rotation `kid`.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if `biscuit-auth` rejects the seed bytes.
    pub fn from_seed_bytes(
        kid: u32,
        seed: [u8; 32],
        created_at_unix: u64,
    ) -> Result<Self, AuthError> {
        let signing_key = SigningKey::from_bytes(&seed);
        let priv_key = PrivateKey::from_bytes(&seed, Algorithm::Ed25519)
            .map_err(|e| AuthError::InvalidKey(format!("biscuit private key: {e}")))?;
        let biscuit_keypair = KeyPair::from(&priv_key);
        Ok(Self {
            kid,
            signing_key,
            biscuit_keypair,
            created_at_unix,
        })
    }

    /// Returns the numeric key rotation ID (`kid`).
    pub const fn kid(&self) -> u32 {
        self.kid
    }

    /// Returns the 32-byte Ed25519 public key encoded as 64 lowercase hex characters.
    pub fn public_key_hex(&self) -> String {
        encode_hex(self.signing_key.verifying_key().as_bytes())
    }

    /// Returns the public [`BiscuitRootKeyInfo`] entry for `/.well-known/vane-keys.json`.
    pub fn root_key_info(&self) -> BiscuitRootKeyInfo {
        BiscuitRootKeyInfo {
            kid: self.kid,
            alg: "Ed25519".to_owned(),
            public_key_hex: self.public_key_hex(),
            status: "active".to_owned(),
            created_at_unix: self.created_at_unix,
        }
    }

    /// Returns a reference to the underlying Ed25519 [`SigningKey`] for signing safety feeds.
    pub const fn signing_key(&self) -> &SigningKey {
        &self.signing_key
    }

    /// Issues a base64-encoded Ed25519 Biscuit token bound to `(user_id, peer_endpoint_id_hex)`
    /// with `roles` and a strict `ttl_secs` expiration check (default `900 s` = 15 minutes).
    ///
    /// # Errors
    /// Returns [`AuthError::Issuance`] if Datalog construction or signing fails.
    pub fn issue_session_token(
        &self,
        user_id: &str,
        peer_endpoint_id_hex: &str,
        roles: &[&str],
        now_unix: u64,
        ttl_secs: u64,
    ) -> Result<String, AuthError> {
        let expires_at = i64::try_from(now_unix.saturating_add(ttl_secs))
            .map_err(|_| AuthError::Issuance("expiration timestamp overflow".to_owned()))?;

        let mut params = HashMap::<String, Term>::new();
        params.insert("user_id".to_owned(), Term::Str(user_id.to_owned()));
        params.insert(
            "endpoint_id".to_owned(),
            Term::Str(peer_endpoint_id_hex.to_ascii_lowercase()),
        );
        params.insert("exp".to_owned(), Term::Integer(expires_at));

        let mut source = String::from(
            "user({user_id});\n\
             endpoint_id({endpoint_id});\n\
             expires_at({exp});\n\
             check if time($t), $t <= {exp};\n",
        );

        for (idx, role) in roles.iter().enumerate() {
            let key = format!("role_{idx}");
            params.insert(key.clone(), Term::Str((*role).to_owned()));
            let _ = writeln!(source, "role({{{key}}});");
        }

        let builder = Biscuit::builder()
            .root_key_id(self.kid)
            .code_with_params(source, params, HashMap::new())
            .map_err(|e| AuthError::Issuance(format!("build biscuit datalog: {e}")))?;

        let biscuit = builder
            .build(&self.biscuit_keypair)
            .map_err(|e| AuthError::Issuance(format!("sign biscuit: {e}")))?;

        biscuit
            .to_base64()
            .map_err(|e| AuthError::Issuance(format!("base64 encode biscuit: {e}")))
    }
}

/// Offline Ed25519 + Datalog Biscuit verifier embedded in dedicated servers (`vane-server-app`).
///
/// Validates tokens in microseconds with zero network round-trips using cached public keys from
/// `/.well-known/vane-keys.json` and the latest signed [`SafetyBlocklistPayload`].
#[derive(Debug, Clone, Default)]
pub struct OfflineBiscuitVerifier {
    /// `kid -> Biscuit PublicKey`
    keys_by_kid: BTreeMap<u32, PublicKey>,
    /// Fallback verifying key when a token omits `root_key_id`.
    default_key: Option<PublicKey>,
}

impl OfflineBiscuitVerifier {
    /// Builds an offline verifier from a [`VaneWellKnownKeys`] discovery document.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if any public key hex string is malformed.
    pub fn from_well_known(doc: &VaneWellKnownKeys) -> Result<Self, AuthError> {
        let mut verifier = Self::default();
        for key_info in &doc.keys {
            verifier.add_root_public_key_hex(key_info.kid, &key_info.public_key_hex)?;
        }
        Ok(verifier)
    }

    /// Registers a trusted Ed25519 root public key under rotation ID `kid`.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] if `public_key_hex` is not a valid 32-byte Ed25519 key.
    pub fn add_root_public_key_hex(
        &mut self,
        kid: u32,
        public_key_hex: &str,
    ) -> Result<(), AuthError> {
        let bytes = decode_hex_32(public_key_hex)?;
        let pubkey = PublicKey::from_bytes(&bytes, Algorithm::Ed25519)
            .map_err(|e| AuthError::InvalidKey(format!("parse biscuit pubkey: {e}")))?;
        self.keys_by_kid.insert(kid, pubkey);
        if self.default_key.is_none() {
            self.default_key = Some(pubkey);
        }
        Ok(())
    }

    /// Verifies `token_b64` completely offline against `expected_peer_endpoint_id`, `now_unix`,
    /// `required_role` (e.g. `"player"`), and `globally_banned_users`.
    ///
    /// Enforces:
    /// 1. Cryptographic Ed25519 Biscuit signature chain against trusted root key (`kid`).
    /// 2. Expiration check (`check if time($t), $t <= $exp`).
    /// 3. Proof-of-possession endpoint binding (`check if endpoint_id($id), peer_endpoint_id($id)`).
    /// 4. Offline global-ban denial (`deny if user($u), global_ban($u)`).
    /// 5. Role capability grant (`allow if role($required_role)`).
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidToken`] on signature/format failure or
    /// [`AuthError::Unauthorized`] if any Datalog check or ban rule rejects the token.
    pub fn verify_offline(
        &self,
        token_b64: &str,
        expected_peer_endpoint_id: &str,
        required_role: &str,
        now_unix: u64,
        globally_banned_users: &BTreeSet<String>,
    ) -> Result<VerifiedIdentity, AuthError> {
        let biscuit = Biscuit::from_base64(token_b64, |kid: Option<u32>| match kid {
            Some(id) => self
                .keys_by_kid
                .get(&id)
                .copied()
                .ok_or(biscuit_auth::error::Format::UnknownPublicKey),
            None => self
                .default_key
                .ok_or(biscuit_auth::error::Format::UnknownPublicKey),
        })
        .map_err(|e| AuthError::InvalidToken(format!("signature/decode failed: {e}")))?;

        let now_i64 = i64::try_from(now_unix)
            .map_err(|_| AuthError::Unauthorized("clock timestamp overflow".to_owned()))?;

        let mut params = HashMap::<String, Term>::new();
        params.insert("now".to_owned(), Term::Integer(now_i64));
        params.insert(
            "peer_id".to_owned(),
            Term::Str(expected_peer_endpoint_id.to_ascii_lowercase()),
        );
        params.insert("req_role".to_owned(), Term::Str(required_role.to_owned()));

        let mut policy = String::from(
            "time({now});\n\
             peer_endpoint_id({peer_id});\n\
             check if endpoint_id($id), peer_endpoint_id($id);\n\
             deny if user($u), global_ban($u);\n\
             allow if role({req_role});\n",
        );

        for (idx, banned) in globally_banned_users.iter().enumerate() {
            let key = format!("ban_{idx}");
            params.insert(key.clone(), Term::Str(banned.clone()));
            let _ = writeln!(policy, "global_ban({{{key}}});");
        }

        let mut authorizer = AuthorizerBuilder::new()
            .code_with_params(policy, params, HashMap::new())
            .map_err(|e| AuthError::Unauthorized(format!("build authorizer: {e}")))?
            .build(&biscuit)
            .map_err(|e| AuthError::Unauthorized(format!("attach biscuit: {e}")))?;

        authorizer
            .authorize()
            .map_err(|e| AuthError::Unauthorized(format!("policy rejected: {e}")))?;

        // Extract verified authority facts directly from the authorized Datalog world.
        let identities: Vec<(String, String, i64)> = authorizer
            .query_all("data($u, $ep, $exp) <- user($u), endpoint_id($ep), expires_at($exp)")
            .map_err(|e| AuthError::Unauthorized(format!("query identity facts: {e}")))?;
        let (user_id, endpoint_id, expires_at_unix) =
            identities.into_iter().next().ok_or_else(|| {
                AuthError::Unauthorized("token missing user/endpoint facts".to_owned())
            })?;

        let roles: Vec<(String,)> = authorizer
            .query_all("data($r) <- role($r)")
            .map_err(|e| AuthError::Unauthorized(format!("query role facts: {e}")))?;

        Ok(VerifiedIdentity {
            user_id,
            endpoint_id,
            roles: roles.into_iter().map(|(r,)| r).collect(),
            expires_at_unix,
        })
    }
}

/// Unsigned body of the Ed25519-signed safety blocklist delta feed (`GET /v1/safety/blocklist`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyBlocklistPayload {
    /// Monotonic feed revision number.
    pub revision: u64,
    /// Feed generation timestamp (Unix seconds).
    pub generated_at_unix: u64,
    /// Globally banned user account IDs (fed into Biscuit `global_ban($u)`).
    pub banned_users: BTreeSet<String>,
    /// Delisted dedicated server `iroh` `EndpointId` hex strings.
    pub delisted_servers: BTreeSet<String>,
    /// DMCA-removed or malicious BLAKE3 asset blob hashes.
    pub blocked_blobs: BTreeSet<AssetHash>,
}

/// Ed25519-signed safety blocklist document served at `GET /v1/safety/blocklist`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedSafetyBlocklist {
    /// Key rotation ID of the signing root key.
    pub kid: u32,
    /// Blocklist payload covered by `signature_hex`.
    pub payload: SafetyBlocklistPayload,
    /// Lowercase 128-hex-character Ed25519 signature over canonical CBOR(payload).
    pub signature_hex: String,
}

impl SignedSafetyBlocklist {
    /// Signs `payload` with the Control Plane's Ed25519 root key (`kid`).
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if CBOR serialization fails.
    pub fn sign(
        kid: u32,
        payload: SafetyBlocklistPayload,
        signing_key: &SigningKey,
    ) -> Result<Self, AuthError> {
        let bytes = canonical_cbor(&payload)?;
        let sig = signing_key.sign(&bytes);
        Ok(Self {
            kid,
            payload,
            signature_hex: encode_hex(&sig.to_bytes()),
        })
    }

    /// Computes a deterministic HTTP `ETag` digest (`"<blake3-prefix>"`) for conditional requests.
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if CBOR serialization fails.
    pub fn etag(&self) -> Result<String, AuthError> {
        let bytes = canonical_cbor(&self.payload)?;
        let digest = AssetHash::hash_bytes(&bytes).to_string();
        Ok(format!("\"{}\"", &digest[..24]))
    }

    /// Verifies the Ed25519 signature against `verifying_key`.
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidSignature`] if signature decoding or verification fails.
    pub fn verify(&self, verifying_key: &VerifyingKey) -> Result<(), AuthError> {
        let sig_bytes = decode_hex_64(&self.signature_hex)?;
        let sig = Signature::from_bytes(&sig_bytes);
        let bytes = canonical_cbor(&self.payload)?;
        verifying_key.verify(&bytes, &sig).map_err(|_| {
            AuthError::InvalidSignature("safety blocklist signature mismatch".to_owned())
        })
    }
}

/// Unsigned dedicated server heartbeat payload sent every `30 s` to `POST /v1/servers/heartbeat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerHeartbeatPayload {
    /// Server's Ed25519 / `iroh` `EndpointId` (64 lowercase hex chars).
    pub endpoint_id: String,
    /// World `UUIDv7` identifier hosted by this server.
    pub world_id: String,
    /// Human-readable server title.
    pub title: String,
    /// Geographic region tag (e.g. `"eu-west"`, `"us-east"`, `"me-central"`).
    pub region: String,
    /// Searchable tags (e.g. `["voidbreaker", "pvp", "60hz"]`).
    pub tags: Vec<String>,
    /// Current active player count.
    pub players_online: u32,
    /// Maximum player capacity.
    pub max_players: u32,
    /// Whether the server requires Biscuit authentication (`true`) or allows LAN `auth = "none"`.
    pub requires_biscuit_auth: bool,
    /// Heartbeat creation timestamp (Unix seconds).
    pub timestamp_unix: u64,
}

/// Ed25519-signed server heartbeat submitted to `POST /v1/servers/heartbeat`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedServerHeartbeat {
    /// Server heartbeat metadata.
    pub payload: ServerHeartbeatPayload,
    /// Lowercase 128-hex-char Ed25519 signature produced by the server's own Ed25519 keypair
    /// (matching `payload.endpoint_id`).
    pub signature_hex: String,
}

impl SignedServerHeartbeat {
    /// Signs `payload` using the server's Ed25519 [`SigningKey`].
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if CBOR serialization fails.
    pub fn sign(
        payload: ServerHeartbeatPayload,
        server_key: &SigningKey,
    ) -> Result<Self, AuthError> {
        let bytes = canonical_cbor(&payload)?;
        let sig = server_key.sign(&bytes);
        Ok(Self {
            payload,
            signature_hex: encode_hex(&sig.to_bytes()),
        })
    }

    /// Verifies that `signature_hex` was produced by the Ed25519 public key encoded in
    /// `payload.endpoint_id` (self-certifying `EndpointId` proof!).
    ///
    /// # Errors
    /// Returns [`AuthError::InvalidKey`] or [`AuthError::InvalidSignature`].
    pub fn verify_self_signed(&self) -> Result<(), AuthError> {
        let pk_bytes = decode_hex_32(&self.payload.endpoint_id)?;
        let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| AuthError::InvalidKey(format!("server endpoint_id key: {e}")))?;
        let sig_bytes = decode_hex_64(&self.signature_hex)?;
        let sig = Signature::from_bytes(&sig_bytes);
        let bytes = canonical_cbor(&self.payload)?;
        verifying_key.verify(&bytes, &sig).map_err(|_| {
            AuthError::InvalidSignature("server heartbeat signature mismatch".to_owned())
        })
    }
}

/// Verifies a client's Ed25519 proof-of-possession signature over a login challenge message,
/// proving the client actually owns the private key behind `endpoint_id_hex`.
///
/// # Errors
/// Returns [`AuthError::InvalidKey`] or [`AuthError::InvalidSignature`].
pub fn verify_endpoint_proof_of_possession(
    endpoint_id_hex: &str,
    message: &[u8],
    signature_hex: &str,
) -> Result<(), AuthError> {
    let pk_bytes = decode_hex_32(endpoint_id_hex)?;
    let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
        .map_err(|e| AuthError::InvalidKey(format!("client endpoint_id pubkey: {e}")))?;
    let sig_bytes = decode_hex_64(signature_hex)?;
    let sig = Signature::from_bytes(&sig_bytes);
    verifying_key
        .verify(message, &sig)
        .map_err(|_| AuthError::InvalidSignature("endpoint proof-of-possession failed".to_owned()))
}

/// Returns current wall-clock Unix epoch timestamp in seconds.
pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Decodes a 64-character hex string into 32 raw bytes.
///
/// # Errors
/// Returns [`AuthError::InvalidKey`] on invalid length or non-hex bytes.
pub fn decode_hex_32(hex: &str) -> Result<[u8; 32], AuthError> {
    decode_hex_fixed::<32>(hex).map_err(|e| AuthError::InvalidKey(e.to_owned()))
}

/// Decodes a 128-character hex string into 64 raw bytes.
///
/// # Errors
/// Returns [`AuthError::InvalidSignature`] on invalid length or non-hex bytes.
pub fn decode_hex_64(hex: &str) -> Result<[u8; 64], AuthError> {
    decode_hex_fixed::<64>(hex).map_err(|e| AuthError::InvalidSignature(e.to_owned()))
}

/// Encodes raw bytes into lowercase hexadecimal.
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn canonical_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, AuthError> {
    let mut out = Vec::with_capacity(256);
    ciborium::into_writer(value, &mut out)
        .map_err(|e| AuthError::Encoding(format!("cbor encode: {e}")))?;
    Ok(out)
}

fn decode_hex_fixed<const N: usize>(hex: &str) -> Result<[u8; N], &'static str> {
    let bytes = hex.as_bytes();
    if bytes.len() != N * 2 {
        return Err("unexpected hex length");
    }
    let mut out = [0_u8; N];
    for i in 0..N {
        let hi = nibble(bytes[i * 2])?;
        let lo = nibble(bytes[i * 2 + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn nibble(b: u8) -> Result<u8, &'static str> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err("invalid hex character"),
    }
}
