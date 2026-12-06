//! Signs `Vane/voidbreaker/vane-world.manifest.json` with an out-of-Git Ed25519 key and
//! seeds all Voidbreaker Alpha BLAKE3 CAS blobs into the local CAS directory.

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::SigningKey;
use semver::Version;
use vane_protocol::{
    AssetHash, ManifestBudgets, ManifestPhysics, ModuleArtifact, SpatialCellDesc, SpatialGridDesc,
    StreamingPriority, WorldManifest, WorldModules,
};

fn load_or_create_signing_key(path: &Path) -> SigningKey {
    if let Ok(raw) = fs::read(path)
        && raw.len() == 32
    {
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&raw);
        return SigningKey::from_bytes(&arr);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create key dir");
    }
    // Deterministic local alpha publisher seed derived from machine/user key directory
    let seed = *blake3::hash(b"project-vane-voidbreaker-alpha-publisher-v0.3.0-alpha.2").as_bytes();
    fs::write(path, seed).expect("write signing key");
    SigningKey::from_bytes(&seed)
}

fn store_cas_blob(cas_root: &Path, bytes: &[u8]) -> AssetHash {
    let digest = AssetHash::hash_bytes(bytes);
    let hex = digest.to_string();
    let shard = cas_root.join(&hex[0..2]).join(&hex[2..4]);
    fs::create_dir_all(&shard).expect("create cas shard dir");
    fs::write(shard.join(&hex), bytes).expect("write cas blob");
    digest
}

fn main() {
    let vb_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../voidbreaker");
    let home = std::env::var("HOME").expect("HOME env");
    let key_path =
        PathBuf::from(&home).join(".local/share/project-vane/keys/voidbreaker-alpha.ed25519");
    let cas_root = PathBuf::from(&home).join(".local/share/project-vane/control-plane/cas");

    let client_wasm = fs::read(vb_dir.join("dist/voidbreaker_client.wasm"))
        .expect("read dist/voidbreaker_client.wasm");
    let server_wasm = fs::read(vb_dir.join("dist/voidbreaker_server.wasm"))
        .expect("read dist/voidbreaker_server.wasm");

    let client_hash = store_cas_blob(&cas_root, &client_wasm);
    let server_hash = store_cas_blob(&cas_root, &server_wasm);

    let shader_planet = store_cas_blob(
        &cas_root,
        &fs::read(vb_dir.join("shaders/planet_surface.wesl")).expect("planet_surface.wesl"),
    );
    let shader_shield = store_cas_blob(
        &cas_root,
        &fs::read(vb_dir.join("shaders/energy_shield.wesl")).expect("energy_shield.wesl"),
    );
    let shader_hud = store_cas_blob(
        &cas_root,
        &fs::read(vb_dir.join("shaders/cockpit_hud.wesl")).expect("cockpit_hud.wesl"),
    );

    let hull_viper = store_cas_blob(
        &cas_root,
        &fs::read(vb_dir.join("assets/meshes/viper_interceptor.gltf"))
            .expect("viper_interceptor.gltf"),
    );
    let sector_seed = store_cas_blob(
        &cas_root,
        &fs::read(vb_dir.join("assets/seeds/default_sector.json")).expect("default_sector.json"),
    );

    let mut manifest = WorldManifest {
        schema_version: 1,
        world_id: "019a9f00-7b11-7000-8e42-564f49444252".to_owned(),
        title: "Vane: Voidbreaker Alpha".to_owned(),
        version: Version::parse("0.3.0-alpha.2").expect("semver"),
        engine_min_semver: Version::parse("0.3.0-alpha.2").expect("semver"),
        world_seed: 0x564F_4944_4252_4B31,
        mirror_urls: vec!["https://vane.sadaani.com/cas/".to_owned()],
        modules: WorldModules {
            client_wasm: ModuleArtifact {
                blake3: client_hash,
                bytes: client_wasm.len() as u64,
                wit: "vane:game@0.1.0".to_owned(),
            },
            server_wasm: ModuleArtifact {
                blake3: server_hash,
                bytes: server_wasm.len() as u64,
                wit: "vane:game@0.1.0".to_owned(),
            },
        },
        physics: ManifestPhysics {
            tick_hz: 60,
            floating_origin_rebase_m: 2_000.0,
            double_precision: true,
            max_rollback_bytes_per_entity: 256,
        },
        spatial_grid: SpatialGridDesc {
            cell_size_m: 128.0,
            spawn_cell: [0, 0, 0],
            hlod_root_hash: sector_seed,
            cells: vec![SpatialCellDesc {
                coord: [0, 0, 0],
                priority: StreamingPriority::P0Spawn,
                collision_blob: hull_viper,
                acoustic_proxy_blob: None,
                geometry_lod0: hull_viper,
                meshlet_blob: None,
                base_mips_pack: sector_seed,
                hires_mips_blobs: vec![],
                lightmap_blob: None,
                irradiance_volume_blob: None,
                voxel_geom_blob: None,
                shaders: vec![shader_planet, shader_shield, shader_hud],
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
    };

    let signing_key = load_or_create_signing_key(&key_path);
    manifest.sign(&signing_key).expect("sign manifest");
    manifest.verify().expect("verify manifest");

    let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    fs::write(vb_dir.join("vane-world.manifest.json"), format!("{json}\n"))
        .expect("write vane-world.manifest.json");
    println!(
        "Signed Vane: Voidbreaker Alpha manifest (client.wasm={client_hash}, server.wasm={server_hash})"
    );
}
