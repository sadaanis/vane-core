//! Signs `Vane/sdk/starter-kit/starter_sandbox/vane-world.manifest.json` with an out-of-Git
//! Ed25519 key and seeds the Starter Sandbox `.wasm` blob into the local CAS directory.

use std::fs;
use std::path::PathBuf;

use ed25519_dalek::SigningKey;
use semver::Version;
use vane_protocol::{
    AssetHash, ManifestBudgets, ManifestPhysics, ModuleArtifact, SpatialGridDesc, WorldManifest,
    WorldModules,
};

fn main() {
    let sb_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../sdk/starter-kit/starter_sandbox");
    let home = std::env::var("HOME").expect("HOME env");
    let key_path =
        PathBuf::from(&home).join(".local/share/project-vane/keys/voidbreaker-alpha.ed25519");
    let cas_root = PathBuf::from(&home).join(".local/share/project-vane/control-plane/cas");

    let raw_key = fs::read(&key_path).expect("read existing out-of-Git Ed25519 key");
    let mut key_bytes = [0_u8; 32];
    key_bytes.copy_from_slice(&raw_key[..32]);
    let signing_key = SigningKey::from_bytes(&key_bytes);

    let wasm_bytes =
        fs::read(sb_dir.join("dist/starter_sandbox.wasm")).expect("read starter_sandbox.wasm");
    let wasm_hash = AssetHash::hash_bytes(&wasm_bytes);
    let hex = wasm_hash.to_string();
    let shard = cas_root.join(&hex[0..2]).join(&hex[2..4]);
    fs::create_dir_all(&shard).expect("create cas shard dir");
    fs::write(shard.join(&hex), &wasm_bytes).expect("store starter_sandbox blob in local CAS");

    let mut manifest = WorldManifest {
        schema_version: 1,
        world_id: "019a9f00-7b11-7000-8e42-535441525445".to_owned(),
        title: "Vane Starter Kit Sandbox".to_owned(),
        version: Version::parse("0.3.0-alpha.3").expect("semver"),
        engine_min_semver: Version::parse("0.3.0-alpha.3").expect("semver"),
        world_seed: 0x5354_4152_5445_5231,
        mirror_urls: vec!["https://vane.sadaani.com/cas/".to_owned()],
        modules: WorldModules {
            client_wasm: ModuleArtifact {
                blake3: wasm_hash,
                bytes: wasm_bytes.len() as u64,
                wit: "vane:game@0.1.0".to_owned(),
            },
            server_wasm: ModuleArtifact {
                blake3: wasm_hash,
                bytes: wasm_bytes.len() as u64,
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
            hlod_root_hash: AssetHash::ZERO,
            cells: Vec::new(),
        },
        budgets: ManifestBudgets {
            max_draw_calls: 2500,
            max_vram_mb: 2048,
            max_post_passes: 2,
            max_wasm_memory_mb: 128,
        },
        publisher_pubkey: String::new(),
        signature: String::new(),
    };

    manifest.sign(&signing_key).expect("sign manifest");
    manifest.verify().expect("verify manifest");
    let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    fs::write(sb_dir.join("vane-world.manifest.json"), format!("{json}\n"))
        .expect("write starter_sandbox/vane-world.manifest.json");
    println!("Signed starter_sandbox/vane-world.manifest.json (wasm={wasm_hash})");
}
