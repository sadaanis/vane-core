//! Canonical Ed25519-signed `vane-world.manifest.json` schema and cryptographic verification.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use semver::Version;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::AssetHash;

/// Hard per-entity rollback byte ceiling enforced across client and server hosts (`16 KiB`).
pub const MAX_ROLLBACK_BYTES_CAP: u32 = 16 * 1024;

/// Hard guest linear memory cap (`128 MiB` default ceiling).
pub const MAX_WASM_MEMORY_MB_CAP: u32 = 128;

/// Hard maximum untrusted full-screen post-processing passes (`3`).
pub const MAX_POST_PASSES_CAP: u32 = 3;

/// Errors returned during manifest validation, signing, or Ed25519 verification.
#[derive(Debug, Error)]
pub enum ManifestError {
    /// Unsupported manifest schema version.
    #[error("unsupported manifest schema_version {0}")]
    UnsupportedSchemaVersion(u32),
    /// Rollback buffer limit exceeds hard platform ceiling.
    #[error(
        "max_rollback_bytes_per_entity ({0}) exceeds platform ceiling ({MAX_ROLLBACK_BYTES_CAP})"
    )]
    RollbackBudgetExceeded(u32),
    /// Guest Wasm memory budget exceeds hard platform ceiling.
    #[error("max_wasm_memory_mb ({0}) exceeds platform ceiling ({MAX_WASM_MEMORY_MB_CAP})")]
    WasmMemoryBudgetExceeded(u32),
    /// Post-processing pass budget exceeds hard shader guardrail ceiling.
    #[error("max_post_passes ({0}) exceeds platform ceiling ({MAX_POST_PASSES_CAP})")]
    PostPassBudgetExceeded(u32),
    /// Invalid Ed25519 public key encoding.
    #[error("invalid publisher ed25519 public key: {0}")]
    InvalidPublicKey(String),
    /// Invalid Ed25519 signature encoding.
    #[error("invalid manifest ed25519 signature: {0}")]
    InvalidSignature(String),
    /// Cryptographic signature verification failed.
    #[error("manifest ed25519 signature verification failed")]
    SignatureVerificationFailed,
    /// Deterministic CBOR serialization failure.
    #[error("canonical cbor serialization error: {0}")]
    CanonicalEncoding(String),
}

/// Streaming priority class for spatial cells in [`WorldManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StreamingPriority {
    /// P0 Blocking — spawn-critical (`< 2.0 s` target).
    #[serde(rename = "P0_SPAWN")]
    P0Spawn,
    /// P1 Immediate post-spawn (LOD0 meshes, avatars, critical SFX).
    #[serde(rename = "P1_IMMEDIATE")]
    P1Immediate,
    /// P2 Proximity horizon (`3x3` cells + HLOD).
    #[serde(rename = "P2_HORIZON")]
    P2Horizon,
    /// P3 Camera-driven detail (2K/4K mip chunks).
    #[serde(rename = "P3_DETAIL")]
    P3Detail,
    /// P4 Background speculative velocity-vector prefetch.
    #[serde(rename = "P4_SPECULATIVE")]
    P4Speculative,
}

/// Content-addressed WebAssembly guest module descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleArtifact {
    /// 256-bit BLAKE3 digest of the `.wasm` component.
    pub blake3: AssetHash,
    /// Exact expected byte length.
    pub bytes: u64,
    /// Canonical WIT contract version (e.g. `"vane:game@0.1.0"`).
    pub wit: String,
}

/// Client and authoritative server Wasm module pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldModules {
    /// Client-side prediction & presentation module (`guest-module` world).
    pub client_wasm: ModuleArtifact,
    /// Server-side authoritative module (`server-guest-module` world).
    pub server_wasm: ModuleArtifact,
}

/// Deterministic physics simulation settings embedded in the manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestPhysics {
    /// Authoritative simulation tick rate in Hz (default `60`).
    pub tick_hz: u16,
    /// Sector distance in meters before automatic floating-origin rebasing (default `2000.0`).
    pub floating_origin_rebase_m: f32,
    /// Enable `f64` double-precision Jolt coordinates for orbital/planetary scales.
    pub double_precision: bool,
    /// Explicit per-entity rollback byte slice cap (`<= 16_384`, `256` for Voidbreaker).
    pub max_rollback_bytes_per_entity: u32,
}

/// Content-addressed assets bound to a single spatial cell (`128 m` cube).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialCellDesc {
    /// Integer spatial cell coordinate `[x, y, z]`.
    pub coord: [i32; 3],
    /// Streaming queue priority class.
    pub priority: StreamingPriority,
    /// Static collision mesh/heightfield blob.
    pub collision_blob: AssetHash,
    /// Lightweight tagged acoustic occlusion proxy blob for Steam Audio.
    pub acoustic_proxy_blob: Option<AssetHash>,
    /// LOD0 visual geometry blob.
    pub geometry_lod0: AssetHash,
    /// Optional desktop virtualized meshlet cluster blob.
    pub meshlet_blob: Option<AssetHash>,
    /// Base `128x128` mipmap pack (P0 spawn-critical).
    pub base_mips_pack: AssetHash,
    /// Progressive 2K/4K mipmap chunk hashes.
    #[serde(default)]
    pub hires_mips_blobs: Vec<AssetHash>,
    /// Optional baked UASTC `.ktx2` lightmap blob.
    pub lightmap_blob: Option<AssetHash>,
    /// Optional baked 3D `IrradianceVolume` RGB9E5 blob.
    pub irradiance_volume_blob: Option<AssetHash>,
    /// Optional pre-voxelized static `VoxelGI` 3D brick blob.
    pub voxel_geom_blob: Option<AssetHash>,
    /// Validated WESL/WGSL shader chunk hashes used in this cell.
    #[serde(default)]
    pub shaders: Vec<AssetHash>,
}

/// World-level spatial partitioning metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialGridDesc {
    /// Edge length of each spatial cell in meters (default `128.0`).
    pub cell_size_m: f32,
    /// Spawn cell integer coordinate.
    pub spawn_cell: [i32; 3],
    /// World-wide distant skyline HLOD proxy root digest.
    pub hlod_root_hash: AssetHash,
    /// Manifested spatial cells.
    pub cells: Vec<SpatialCellDesc>,
}

/// Enforced performance and memory budgets for a published world.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBudgets {
    /// Maximum draw calls per frame (platform cap `4000`).
    pub max_draw_calls: u32,
    /// Maximum VRAM target in MiB.
    pub max_vram_mb: u32,
    /// Maximum untrusted full-screen post-processing passes (`<= 3`).
    pub max_post_passes: u32,
    /// Maximum Wasm guest linear memory in MiB (`<= 128`).
    pub max_wasm_memory_mb: u32,
}

/// Canonical unsigned payload hashed and signed with Ed25519.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct CanonicalManifestBody<'a> {
    schema_version: u32,
    world_id: &'a str,
    title: &'a str,
    version: &'a Version,
    engine_min_semver: &'a Version,
    world_seed: u64,
    mirror_urls: &'a [String],
    modules: &'a WorldModules,
    physics: &'a ManifestPhysics,
    spatial_grid: &'a SpatialGridDesc,
    budgets: &'a ManifestBudgets,
    publisher_pubkey: &'a str,
}

/// Canonical Ed25519-signed `vane-world.manifest.json` root document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldManifest {
    /// Manifest schema version (currently `1`).
    pub schema_version: u32,
    /// Globally unique world `UUIDv7` identifier.
    pub world_id: String,
    /// Human-readable world title.
    pub title: String,
    /// World release `SemVer`.
    pub version: Version,
    /// Minimum compatible Project Vane engine `SemVer`.
    pub engine_min_semver: Version,
    /// 64-bit deterministic procedural generation seed.
    pub world_seed: u64,
    /// Optional HTTP/3 Cloudflare R2 / S3 chunk mirror base URLs.
    #[serde(default)]
    pub mirror_urls: Vec<String>,
    /// Client and server WebAssembly component artifacts.
    pub modules: WorldModules,
    /// Deterministic physics configuration.
    pub physics: ManifestPhysics,
    /// Spatial streaming grid and cell descriptors.
    pub spatial_grid: SpatialGridDesc,
    /// Static performance and resource limits.
    pub budgets: ManifestBudgets,
    /// Publisher Ed25519 public key prefixed with `"ed25519:"` + 64 lowercase hex chars.
    pub publisher_pubkey: String,
    /// Ed25519 signature over canonical CBOR payload prefixed with `"ed25519:"` + 128 hex chars.
    pub signature: String,
}

impl WorldManifest {
    /// Validates structural bounds and hard safety ceilings (independent of signature).
    ///
    /// # Errors
    /// Returns [`ManifestError`] if schema version or safety budgets exceed hard ceilings.
    pub fn validate_budgets(&self) -> Result<(), ManifestError> {
        if self.schema_version != 1 {
            return Err(ManifestError::UnsupportedSchemaVersion(self.schema_version));
        }
        if self.physics.max_rollback_bytes_per_entity > MAX_ROLLBACK_BYTES_CAP {
            return Err(ManifestError::RollbackBudgetExceeded(
                self.physics.max_rollback_bytes_per_entity,
            ));
        }
        if self.budgets.max_wasm_memory_mb > MAX_WASM_MEMORY_MB_CAP {
            return Err(ManifestError::WasmMemoryBudgetExceeded(
                self.budgets.max_wasm_memory_mb,
            ));
        }
        if self.budgets.max_post_passes > MAX_POST_PASSES_CAP {
            return Err(ManifestError::PostPassBudgetExceeded(
                self.budgets.max_post_passes,
            ));
        }
        Ok(())
    }

    /// Encodes the canonical signable body into deterministic CBOR bytes.
    ///
    /// # Errors
    /// Returns [`ManifestError::CanonicalEncoding`] if CBOR serialization fails.
    pub fn canonical_signing_bytes(&self) -> Result<Vec<u8>, ManifestError> {
        let body = CanonicalManifestBody {
            schema_version: self.schema_version,
            world_id: &self.world_id,
            title: &self.title,
            version: &self.version,
            engine_min_semver: &self.engine_min_semver,
            world_seed: self.world_seed,
            mirror_urls: &self.mirror_urls,
            modules: &self.modules,
            physics: &self.physics,
            spatial_grid: &self.spatial_grid,
            budgets: &self.budgets,
            publisher_pubkey: &self.publisher_pubkey,
        };
        let mut bytes = Vec::with_capacity(512);
        ciborium::into_writer(&body, &mut bytes)
            .map_err(|err| ManifestError::CanonicalEncoding(err.to_string()))?;
        Ok(bytes)
    }

    /// Signs the manifest in place with `signing_key`, setting both `publisher_pubkey` and `signature`.
    ///
    /// # Errors
    /// Returns [`ManifestError`] if budgets fail validation or canonical encoding fails.
    pub fn sign(&mut self, signing_key: &SigningKey) -> Result<(), ManifestError> {
        self.validate_budgets()?;
        let pubkey = signing_key.verifying_key();
        self.publisher_pubkey = format!("ed25519:{}", encode_hex(pubkey.as_bytes()));
        let payload = self.canonical_signing_bytes()?;
        let sig = signing_key.sign(&payload);
        self.signature = format!("ed25519:{}", encode_hex(&sig.to_bytes()));
        Ok(())
    }

    /// Verifies budget bounds and the cryptographic Ed25519 signature over canonical CBOR bytes.
    ///
    /// # Errors
    /// Returns [`ManifestError`] if any budget limit is violated or the signature is invalid.
    pub fn verify(&self) -> Result<AssetHash, ManifestError> {
        self.validate_budgets()?;

        let pk_hex = self
            .publisher_pubkey
            .strip_prefix("ed25519:")
            .ok_or_else(|| ManifestError::InvalidPublicKey("missing ed25519: prefix".to_owned()))?;
        let pk_bytes = decode_hex_fixed::<32>(pk_hex)
            .map_err(|err| ManifestError::InvalidPublicKey(err.to_owned()))?;
        let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|err| ManifestError::InvalidPublicKey(err.to_string()))?;

        let sig_hex = self
            .signature
            .strip_prefix("ed25519:")
            .ok_or_else(|| ManifestError::InvalidSignature("missing ed25519: prefix".to_owned()))?;
        let sig_bytes = decode_hex_fixed::<64>(sig_hex)
            .map_err(|err| ManifestError::InvalidSignature(err.to_owned()))?;
        let signature = Signature::from_bytes(&sig_bytes);

        let payload = self.canonical_signing_bytes()?;
        verifying_key
            .verify(&payload, &signature)
            .map_err(|_| ManifestError::SignatureVerificationFailed)?;

        Ok(AssetHash::hash_bytes(&payload))
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_fixed<const N: usize>(hex: &str) -> Result<[u8; N], &'static str> {
    let bytes = hex.as_bytes();
    if bytes.len() != N * 2 {
        return Err("unexpected hex length");
    }
    let mut out = [0u8; N];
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> WorldManifest {
        WorldManifest {
            schema_version: 1,
            world_id: "019a7c2e-8b4f-7000-8a11-4f9e22c0a11b".to_owned(),
            title: "Vane: Voidbreaker Test Sector".to_owned(),
            version: Version::parse("0.1.0").unwrap(),
            engine_min_semver: Version::parse("0.1.0-alpha.1").unwrap(),
            world_seed: 0x0000_0000_DEAD_BEEF,
            mirror_urls: vec!["https://vane.sadaani.com/cas/".to_owned()],
            modules: WorldModules {
                client_wasm: ModuleArtifact {
                    blake3: AssetHash::hash_bytes(b"client.wasm"),
                    bytes: 4096,
                    wit: "vane:game@0.1.0".to_owned(),
                },
                server_wasm: ModuleArtifact {
                    blake3: AssetHash::hash_bytes(b"server.wasm"),
                    bytes: 4096,
                    wit: "vane:game@0.1.0".to_owned(),
                },
            },
            physics: ManifestPhysics {
                tick_hz: 60,
                floating_origin_rebase_m: 2000.0,
                double_precision: true,
                max_rollback_bytes_per_entity: 256,
            },
            spatial_grid: SpatialGridDesc {
                cell_size_m: 128.0,
                spawn_cell: [0, 0, 0],
                hlod_root_hash: AssetHash::hash_bytes(b"hlod"),
                cells: vec![SpatialCellDesc {
                    coord: [0, 0, 0],
                    priority: StreamingPriority::P0Spawn,
                    collision_blob: AssetHash::hash_bytes(b"col"),
                    acoustic_proxy_blob: Some(AssetHash::hash_bytes(b"acous")),
                    geometry_lod0: AssetHash::hash_bytes(b"lod0"),
                    meshlet_blob: None,
                    base_mips_pack: AssetHash::hash_bytes(b"mips"),
                    hires_mips_blobs: vec![],
                    lightmap_blob: None,
                    irradiance_volume_blob: None,
                    voxel_geom_blob: None,
                    shaders: vec![],
                }],
            },
            budgets: ManifestBudgets {
                max_draw_calls: 2500,
                max_vram_mb: 2048,
                max_post_passes: 2,
                max_wasm_memory_mb: 128,
            },
            publisher_pubkey: String::new(),
            signature: String::new(),
        }
    }

    #[test]
    fn manifest_sign_verify_and_tamper_detection() {
        let signing_key = SigningKey::from_bytes(&[7u8; 32]);
        let mut manifest = sample_manifest();
        manifest.sign(&signing_key).unwrap();

        let json = serde_json::to_string_pretty(&manifest).unwrap();
        let mut parsed: WorldManifest = serde_json::from_str(&json).unwrap();
        let digest = parsed.verify().unwrap();
        assert_ne!(digest, AssetHash::ZERO);

        parsed.world_seed ^= 1;
        assert!(matches!(
            parsed.verify(),
            Err(ManifestError::SignatureVerificationFailed)
        ));
    }

    #[test]
    fn manifest_rejects_excessive_rollback_budget() {
        let signing_key = SigningKey::from_bytes(&[9u8; 32]);
        let mut manifest = sample_manifest();
        manifest.physics.max_rollback_bytes_per_entity = MAX_ROLLBACK_BYTES_CAP + 1;
        assert!(matches!(
            manifest.sign(&signing_key),
            Err(ManifestError::RollbackBudgetExceeded(_))
        ));
    }
}
