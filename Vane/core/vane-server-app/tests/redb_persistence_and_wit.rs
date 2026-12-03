//! Phase 5 verification suite for `redb 5.0.1` ACID KV + Compare-And-Swap persistence,
//! `schema_v` migration, hard key/value/world quota enforcement, crash-recovery reopen, and
//! live Wasmtime `vane:game/storage` + `vane:space-coord` WIT security boundary enforcement.

use std::sync::{Arc, Mutex};

use glam::{DVec3, Quat};
use vane_physics::{
    PhysicsBubbleConfig, PhysicsBubbleRegistry, VaneBigPosition, VanePhysicsBody, VaneVelocity,
};
use vane_protocol::{MAX_SAVE_KEY_BYTES, MAX_SAVE_VALUE_BYTES, SaveScope};
use vane_server_app::{RedbWorldStore, ServerHostCallbacks, StorageError, StorageQuotaConfig};
use vane_traits::{GuestRole, WasmHost, WasmHostError};
use vane_wasm_host::{NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost};

const SERVER_STORAGE_AND_COORD_WAT: &str = r#"
(component
  (import "vane:game/storage@0.1.0" (instance $storage
    (export "kv-put" (func (param "scope" string) (param "key" string) (param "val" (list u8)) (result (result (error string)))))
  ))
  (type $vec3 (record (field "x" f32) (field "y" f32) (field "z" f32)))
  (import "vane:game/space-coord@0.1.0" (instance $coord
    (alias outer 1 $vec3 (type $v3_outer))
    (export "vec3" (type $v3 (eq $v3_outer)))
    (export "relative-offset" (func (param "origin-entity" u64) (param "target-entity" u64) (result (option $v3))))
  ))

  (core module $mem_mod
    (memory (export "memory") 2)
    (global $bump (mut i32) (i32.const 1024))
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32)
      (local $p i32)
      (local.set $p (global.get $bump))
      (global.set $bump (i32.add (local.get $p) (local.get 3)))
      (local.get $p)
    )
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $storage "kv-put" (func $kv_put_lift))
  (alias export $coord "relative-offset" (func $rel_off_lift))
  (core func $kv_put_lower (canon lower (func $kv_put_lift) (memory $mem) (realloc $realloc) string-encoding=utf8))
  (core func $rel_off_lower (canon lower (func $rel_off_lift) (memory $mem)))

  (core module $m
    (import "env" "memory" (memory 2))
    (import "storage" "kv-put" (func $kv_put (param i32 i32 i32 i32 i32 i32 i32)))
    (import "coord" "relative-offset" (func $rel_off (param i64 i64 i32)))
    (data (i32.const 16) "global")
    (data (i32.const 32) "beacon")
    (data (i32.const 48) "orbital-ok")

    (func (export "init") (param i64)
      (call $kv_put (i32.const 16) (i32.const 6) (i32.const 32) (i32.const 6) (i32.const 48) (i32.const 10) (i32.const 256))
      (call $rel_off (i64.const 100) (i64.const 200) (i32.const 300))
    )
    (func (export "tick") (param i32 f32))
    (func (export "save-rollback-state") (param i64) (result i32)
      (i32.store (i32.const 0) (i32.const 300))
      (i32.store (i32.const 4) (i32.const 16))
      (i32.const 0)
    )
    (func (export "load-rollback-state") (param i64 i32 i32))
  )

  (core instance $inst (instantiate $m
    (with "env" (instance (export "memory" (memory $mem))))
    (with "storage" (instance (export "kv-put" (func $kv_put_lower))))
    (with "coord" (instance (export "relative-offset" (func $rel_off_lower))))
  ))

  (func (export "init") (param "world-seed" u64) (canon lift (core func $inst "init")))
  (func (export "tick") (param "tick-index" u32) (param "dt-secs" f32) (canon lift (core func $inst "tick")))
  (func (export "save-rollback-state") (param "entity" u64) (result (list u8))
    (canon lift (core func $inst "save-rollback-state") (memory $mem) (realloc $realloc))
  )
  (func (export "load-rollback-state") (param "entity" u64) (param "bytes" (list u8))
    (canon lift (core func $inst "load-rollback-state") (memory $mem) (realloc $realloc))
  )
)
"#;

fn unique_temp_db_path(tag: &str) -> std::path::PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!("vane-redb-{tag}-{}-{ts}.redb", std::process::id()))
}

#[test]
#[allow(clippy::too_many_lines)]
fn redb_acid_persistence_cas_migration_reopen_and_hard_quotas() {
    let db_path = unique_temp_db_path("acid-cas");
    let quota = StorageQuotaConfig {
        max_key_bytes: MAX_SAVE_KEY_BYTES,
        max_value_bytes: MAX_SAVE_VALUE_BYTES,
        max_world_bytes: 4_096, // Tight 4 KiB world cap to deterministically prove quota rejection.
    };

    // 1. Create store, write via CAS, verify stale CAS fails, migrate schema_v 1 -> 2.
    {
        let store = RedbWorldStore::open(&db_path, quota).expect("open redb");
        let scope = SaveScope::Player("pilot_01".to_owned());

        // Insert-only CAS (`expected = None`) succeeds with version 1.
        let v1 = store
            .compare_and_swap(
                "world-voidbreaker",
                scope.clone(),
                b"ship_loadout",
                None,
                1,
                b"viper-mk1".to_vec(),
            )
            .expect("initial CAS insert");
        assert_eq!(v1, 1);

        // Duplicate insert-only CAS (`expected = None`) MUST fail cleanly.
        let dup_err = store
            .compare_and_swap(
                "world-voidbreaker",
                scope.clone(),
                b"ship_loadout",
                None,
                1,
                b"corrupt".to_vec(),
            )
            .expect_err("duplicate insert CAS must fail");
        assert!(matches!(
            dup_err,
            StorageError::CasMismatch {
                expected: None,
                actual: Some(1)
            }
        ));

        // Update CAS with matching version 1 succeeds -> version 2.
        let v2 = store
            .compare_and_swap(
                "world-voidbreaker",
                scope.clone(),
                b"ship_loadout",
                Some(1),
                1,
                b"viper-mk2".to_vec(),
            )
            .expect("CAS update 1->2");
        assert_eq!(v2, 2);

        // Stale CAS with version 1 MUST fail cleanly leaving version 2 intact.
        let stale = store
            .compare_and_swap(
                "world-voidbreaker",
                scope.clone(),
                b"ship_loadout",
                Some(1),
                1,
                b"stale-write".to_vec(),
            )
            .expect_err("stale CAS must fail");
        assert!(matches!(
            stale,
            StorageError::CasMismatch {
                expected: Some(1),
                actual: Some(2)
            }
        ));

        // Schema migration v1 -> v2 atomically upgrades payload and increments version -> 3.
        let migrated = store
            .migrate_record(
                "world-voidbreaker",
                scope.clone(),
                b"ship_loadout",
                2,
                |old_v, payload| {
                    assert_eq!(old_v, 1);
                    let mut next = payload.to_vec();
                    next.extend_from_slice(b":shield_v2");
                    next
                },
            )
            .expect("migrate v1->v2")
            .expect("record exists");
        assert_eq!(migrated.schema_v, 2);
        assert_eq!(migrated.version, 3);
        assert_eq!(migrated.payload, b"viper-mk2:shield_v2");

        // Enforce key > 256 B and value > 64 KiB ceilings.
        let big_key = vec![b'k'; MAX_SAVE_KEY_BYTES + 1];
        assert!(matches!(
            store.put("world-voidbreaker", SaveScope::Global, &big_key, 1, vec![1]),
            Err(StorageError::KeyTooLarge { .. })
        ));
        let big_val = vec![0xAA; MAX_SAVE_VALUE_BYTES + 1];
        assert!(matches!(
            store.put("world-voidbreaker", SaveScope::Global, b"huge", 1, big_val),
            Err(StorageError::ValueTooLarge { .. })
        ));

        // Enforce hard per-world byte quota (4 KiB): writing 3 KiB succeeds, second 3 KiB fails.
        store
            .put(
                "world-voidbreaker",
                SaveScope::Global,
                b"chunk_a",
                1,
                vec![0x11; 3_000],
            )
            .expect("first 3 KiB write within 4 KiB quota");
        let over_quota = store
            .put(
                "world-voidbreaker",
                SaveScope::Global,
                b"chunk_b",
                1,
                vec![0x22; 3_000],
            )
            .expect_err("second 3 KiB write must exceed 4 KiB quota");
        assert!(matches!(
            over_quota,
            StorageError::WorldQuotaExceeded { .. }
        ));

        // Deleting `chunk_a` atomically reclaims quota so `chunk_b` now fits cleanly!
        assert!(
            store
                .delete("world-voidbreaker", SaveScope::Global, b"chunk_a")
                .expect("delete chunk_a")
        );
        store
            .put(
                "world-voidbreaker",
                SaveScope::Global,
                b"chunk_b",
                1,
                vec![0x22; 3_000],
            )
            .expect("chunk_b succeeds after quota reclamation");
    }

    // 2. Simulate restart / crash recovery by reopening the exact .redb file from disk.
    {
        let reopened = RedbWorldStore::open(&db_path, quota).expect("reopen redb after restart");
        let rec = reopened
            .get(
                "world-voidbreaker",
                SaveScope::Player("pilot_01".to_owned()),
                b"ship_loadout",
            )
            .expect("read reopened")
            .expect("migrated record survived restart");
        assert_eq!(rec.version, 3);
        assert_eq!(rec.schema_v, 2);
        assert_eq!(rec.payload, b"viper-mk2:shield_v2");
        assert!(
            reopened
                .world_used_bytes("world-voidbreaker")
                .expect("used bytes")
                >= 3_000
        );
    }

    let _ = std::fs::remove_file(&db_path);
}

#[test]
fn server_wasm_accesses_redb_storage_and_space_coord_while_client_wasm_is_blocked() {
    let db_path = unique_temp_db_path("wit-bridge");
    let store =
        Arc::new(RedbWorldStore::open(&db_path, StorageQuotaConfig::default()).expect("open redb"));

    // Setup fixed-anchor orbital physics bubble at 5,000,000 m with ship (100) and target (200).
    let mut bubbles = PhysicsBubbleRegistry::new();
    let orbit = bubbles
        .create_bubble(PhysicsBubbleConfig::orbital(1, [2500, 0, 0], 100_000.0))
        .expect("create orbit bubble");
    bubbles
        .spawn_entity(
            orbit,
            VanePhysicsBody::dynamic_sphere(100, 1.0),
            VaneBigPosition {
                cell: [2500, 0, 0],
                local: DVec3::new(10.0, 0.0, 0.0),
            },
            Quat::IDENTITY,
            VaneVelocity::default(),
        )
        .expect("spawn ship");
    bubbles
        .spawn_entity(
            orbit,
            VanePhysicsBody::dynamic_sphere(200, 1.0),
            VaneBigPosition {
                cell: [2500, 0, 0],
                local: DVec3::new(35.5, 0.0, 0.0),
            },
            Quat::IDENTITY,
            VaneVelocity::default(),
        )
        .expect("spawn target");
    let bubbles = Arc::new(Mutex::new(bubbles));

    let engine = VaneWasmEngine::new_production().expect("wasmtime engine");
    let wasm = wat::parse_str(SERVER_STORAGE_AND_COORD_WAT).expect("parse wat");
    let cwasm = engine
        .precompile_component(&wasm)
        .expect("precompile server component");
    // SAFETY: precompiled locally above.
    let component = unsafe { engine.deserialize_precompiled(&cwasm).expect("deserialize") };

    // 1. SECURITY GATE: Client role attempting to instantiate a component importing `vane:game/storage` MUST fail!
    let client_attempt = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Client,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    );
    assert!(
        matches!(
            client_attempt,
            Err(WasmHostError::UnauthorizedCapability(_))
        ),
        "client.wasm importing vane:game/storage must be rejected at WIT link time"
    );

    // 2. Server role with live ServerHostCallbacks succeeds and commits directly to redb + reads space-coord!
    let callbacks = ServerHostCallbacks::new("world-orbit", 1, Arc::clone(&store), bubbles);
    let mut server_guest = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Server,
        VaneResourceQuotas::default(),
        Box::new(callbacks),
    )
    .expect("instantiate server guest with storage + space-coord");

    server_guest.init(42, 50).expect("run server guest init");

    // Verify `kv-put` committed directly to ACID redb on disk!
    let committed = store
        .get("world-orbit", SaveScope::Global, b"beacon")
        .expect("read redb")
        .expect("kv-put must persist in redb");
    assert_eq!(committed.payload, b"orbital-ok");

    // Verify `relative-offset(100, 200)` at 5,000,000 m returned Some(Vec3(25.5, 0.0, 0.0))!
    let raw_rel = server_guest
        .save_rollback_state(100, 20)
        .expect("read relative-offset result");
    assert_eq!(raw_rel.len(), 16);
    assert_eq!(raw_rel[0], 1, "option tag must be Some(1)");
    let dx = f32::from_le_bytes(raw_rel[4..8].try_into().unwrap());
    let dy = f32::from_le_bytes(raw_rel[8..12].try_into().unwrap());
    let dz = f32::from_le_bytes(raw_rel[12..16].try_into().unwrap());
    assert!((dx - 25.5).abs() < 1e-4, "expected dx=25.5 m, got {dx}");
    assert!(dy.abs() < 1e-4 && dz.abs() < 1e-4);

    let _ = std::fs::remove_file(&db_path);
}
