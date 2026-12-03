//! Canonical Project Vane wire protocol, Ed25519-signed world manifests, BLAKE3 content
//! hashes, Supervisor/Worker binary IPC framing, save schema versioning, and batched FFI
//! command buffer serialization.

pub mod biscuit;
pub mod blake3_id;
pub mod cmd_buffer;
pub mod handshake;
pub mod ipc;
pub mod manifest;
pub mod save_schema;

pub use biscuit::{
    AuthError, BiscuitIssuer, BiscuitRootKeyInfo, DEFAULT_BISCUIT_TTL_SECS, OfflineBiscuitVerifier,
    SafetyBlocklistPayload, ServerHeartbeatPayload, SignedSafetyBlocklist, SignedServerHeartbeat,
    VaneRelayDiscovery, VaneWellKnownKeys, VerifiedIdentity, current_unix_secs, decode_hex_32,
    decode_hex_64, encode_hex, verify_endpoint_proof_of_possession,
};
pub use blake3_id::{AssetHash, AssetHashError};
pub use cmd_buffer::{
    CommandBufferDecoder, CommandBufferEncoder, CommandHeader, CommandOp, CommandRecord,
    MAX_GUEST_UI_Z_ORDER, MAX_TRANSFORMS_PER_FLUSH, TransformUpdate,
};
pub use handshake::{PROTOCOL_MAGIC, PROTOCOL_VERSION, ProtocolHandshake, ProtocolHandshakeError};
pub use ipc::{IPC_HEADER_LEN, IpcError, IpcFrame, IpcMessageType, MAX_IPC_FRAME_BYTES};
pub use manifest::{
    ManifestBudgets, ManifestError, ManifestPhysics, ModuleArtifact, SpatialCellDesc,
    SpatialGridDesc, StreamingPriority, WorldManifest, WorldModules,
};
pub use save_schema::{
    DEFAULT_WORLD_QUOTA_BYTES, MAX_SAVE_KEY_BYTES, MAX_SAVE_VALUE_BYTES, SaveKeyError,
    SaveRecordKey, SaveScope, SaveValueEnvelope,
};
