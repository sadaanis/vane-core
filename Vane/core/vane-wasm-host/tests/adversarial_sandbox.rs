//! Adversarial and performance verification suite for `vane-wasm-host`.
//!
//! Uses genuine WebAssembly Component Model binaries compiled through Cranelift AOT
//! (`.cwasm`) to verify every Phase 2 security, determinism, and throughput gate.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use vane_protocol::{CommandRecord, MAX_GUEST_UI_Z_ORDER};
use vane_traits::{GuestRole, WasmHost, WasmHostError};
use vane_wasm_host::{
    GuestHostCallbacks, NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost,
};

/// Minimal valid Component Model binary exporting the canonical `guest-module` lifecycle.
///
/// Behavior keyed by `tick_index`:
/// - `tick_index == 999`: infinite loop (must be interrupted by `1 ms` epoch ticker).
/// - `tick_index == 888`: attempts `memory.grow(2200)` (`> 128 MiB`); traps if denied (`-1`).
/// - `save-rollback-state(entity)`:
///   - `entity == 777`: returns `20_000` bytes (`> 16 KiB` hard ceiling).
///   - `entity == 555`: computes non-canonical NaN (`0x7FC1_2345 + 0.0`) and returns its 4 LE bytes.
///   - any other entity: returns `16` bytes containing the stored `world_seed` + `tick_index`.
const ADVERSARIAL_GUEST_WAT: &str = r#"
(component
  (core module $m
    (memory (export "memory") 4)
    (global $seed (mut i64) (i64.const 0))
    (global $last_tick (mut i32) (i32.const 0))
    (global $bump (mut i32) (i32.const 1024))

    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (local.get $new_sz)))
      (local.get $ptr)
    )

    (func (export "init") (param $seed_in i64)
      (global.set $seed (local.get $seed_in))
    )

    (func (export "tick") (param $tick i32) (param $dt f32)
      (global.set $last_tick (local.get $tick))

      ;; tick 999 => infinite loop DoS test
      (if (i32.eq (local.get $tick) (i32.const 999))
        (then
          (loop $inf
            (br $inf)
          )
        )
      )

      ;; tick 888 => memory bomb > 128 MiB (2200 pages = 137.5 MiB)
      (if (i32.eq (local.get $tick) (i32.const 888))
        (then
          (if (i32.eq (memory.grow (i32.const 2200)) (i32.const -1))
            (then
              (unreachable)
            )
          )
        )
      )
    )

    ;; Returns (ptr, len) packed in linear memory at offset 0 (canonical ABI retptr).
    (func (export "save-rollback-state") (param $entity i64) (result i32)
      (local $nan_bits i32)

      ;; entity 777 => oversized 20,000-byte rollback payload (> 16 KiB)
      (if (i64.eq (local.get $entity) (i64.const 777))
        (then
          (i32.store (i32.const 0) (i32.const 4096))
          (i32.store (i32.const 4) (i32.const 20000))
          (return (i32.const 0))
        )
      )

      ;; entity 555 => NaN canonicalization check: non-canonical quiet NaN + 0.0
      (if (i64.eq (local.get $entity) (i64.const 555))
        (then
          (local.set $nan_bits
            (i32.reinterpret_f32
              (f32.add
                (f32.reinterpret_i32 (i32.const 0x7FC12345))
                (f32.const 0.0)
              )
            )
          )
          (i32.store (i32.const 64) (local.get $nan_bits))
          (i32.store (i32.const 0) (i32.const 64))
          (i32.store (i32.const 4) (i32.const 4))
          (return (i32.const 0))
        )
      )

      ;; Normal compact rollback payload: 16 bytes (seed u64 + last_tick u32 + entity_lo u32)
      (i64.store (i32.const 64) (global.get $seed))
      (i32.store (i32.const 72) (global.get $last_tick))
      (i32.store (i32.const 76) (i32.wrap_i64 (local.get $entity)))
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 16))
      (i32.const 0)
    )

    (func (export "load-rollback-state") (param $entity i64) (param $ptr i32) (param $len i32)
      (if (i32.ge_u (local.get $len) (i32.const 12))
        (then
          (global.set $seed (i64.load (local.get $ptr)))
          (global.set $last_tick (i32.load (i32.add (local.get $ptr) (i32.const 8))))
        )
      )
    )
  )

  (core instance $inst (instantiate $m))
  (alias core export $inst "memory" (core memory $mem))
  (alias core export $inst "cabi_realloc" (core func $realloc))

  (func (export "init") (param "world-seed" u64)
    (canon lift (core func $inst "init"))
  )
  (func (export "tick") (param "tick-index" u32) (param "dt-secs" f32)
    (canon lift (core func $inst "tick"))
  )
  (func (export "save-rollback-state") (param "entity" u64) (result (list u8))
    (canon lift (core func $inst "save-rollback-state") (memory $mem) (realloc $realloc))
  )
  (func (export "load-rollback-state") (param "entity" u64) (param "bytes" (list u8))
    (canon lift (core func $inst "load-rollback-state") (memory $mem) (realloc $realloc))
  )
)
"#;

/// Component importing server-only `vane:game/storage@0.1.0`.
/// Must succeed under `GuestRole::Server` and FAIL at link time under `GuestRole::Client`.
const STORAGE_IMPORTING_GUEST_WAT: &str = r#"
(component
  (import "vane:game/storage@0.1.0" (instance $storage
    (export "kv-delete" (func (param "scope" string) (param "key" string) (result (result (error string)))))
  ))

  (core module $m
    (memory (export "memory") 1)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 256))
    (func (export "init") (param i64))
    (func (export "tick") (param i32 f32))
    (func (export "save-rollback-state") (param i64) (result i32)
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 0))
      (i32.const 0)
    )
    (func (export "load-rollback-state") (param i64 i32 i32))
  )

  (core instance $inst (instantiate $m))
  (alias core export $inst "memory" (core memory $mem))
  (alias core export $inst "cabi_realloc" (core func $realloc))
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

/// Component importing `vane:game/world@0.1.0#submit-command-buffer` and flushing a 4,096-entity
/// transform batch plus a spoofed UI Z-order (`i32::MAX`) in a single FFI crossing.
const BATCH_THROUGHPUT_GUEST_WAT: &str = r#"
(component
  (import "vane:game/world@0.1.0" (instance $world
    (export "submit-command-buffer" (func (param "cmd-bytes" (list u8)) (result (result u32 (error string)))))
  ))

  (core module $mem_mod
    (memory (export "memory") 8)
    (func (export "cabi_realloc") (param i32 i32 i32 i32) (result i32) (i32.const 262144))
  )
  (core instance $mem_inst (instantiate $mem_mod))
  (alias core export $mem_inst "memory" (core memory $mem))
  (alias core export $mem_inst "cabi_realloc" (core func $realloc))

  (alias export $world "submit-command-buffer" (func $submit))
  (core func $submit_lower (canon lower (func $submit) (memory $mem) (realloc $realloc)))

  (core module $m
    (import "env" "memory" (memory 8))
    (import "env" "submit" (func $submit (param i32 i32 i32)))

    (func (export "init") (param i64))

    (func (export "tick") (param $tick i32) (param $dt f32)
      (local $i i32)
      (local $off i32)
      (local $base i32)
      (local.set $base (i32.const 1024))

      ;; Header 1: opcode=0x0001 (SetTransforms), flags=0, payload_len = 4096 * 48 = 196608
      (i32.store16 (local.get $base) (i32.const 1))
      (i32.store16 (i32.add (local.get $base) (i32.const 2)) (i32.const 0))
      (i32.store (i32.add (local.get $base) (i32.const 4)) (i32.const 196608))

      ;; Pack 4096 transforms (48 bytes each)
      (local.set $i (i32.const 0))
      (local.set $off (i32.add (local.get $base) (i32.const 8)))
      (loop $fill
        (i64.store (local.get $off) (i64.extend_i32_u (local.get $i)))
        (f32.store (i32.add (local.get $off) (i32.const 8)) (f32.convert_i32_u (local.get $i)))
        (f32.store (i32.add (local.get $off) (i32.const 32)) (f32.const 1.0)) ;; rot.w
        (f32.store (i32.add (local.get $off) (i32.const 36)) (f32.const 1.0)) ;; scale.x
        (f32.store (i32.add (local.get $off) (i32.const 40)) (f32.const 1.0)) ;; scale.y
        (f32.store (i32.add (local.get $off) (i32.const 44)) (f32.const 1.0)) ;; scale.z

        (local.set $off (i32.add (local.get $off) (i32.const 48)))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br_if $fill (i32.lt_u (local.get $i) (i32.const 4096)))
      )

      ;; Header 2: opcode=0x0005 (SetUiZOrder), flags=0, payload_len=8, node=9, z=0x7FFFFFFF (spoof attempt)
      (i32.store16 (local.get $off) (i32.const 5))
      (i32.store16 (i32.add (local.get $off) (i32.const 2)) (i32.const 0))
      (i32.store (i32.add (local.get $off) (i32.const 4)) (i32.const 8))
      (i32.store (i32.add (local.get $off) (i32.const 8)) (i32.const 9))
      (i32.store (i32.add (local.get $off) (i32.const 12)) (i32.const 0x7FFFFFFF))

      ;; Total bytes = 8 + 196608 + 8 + 8 = 196632. Retptr at offset 0.
      (call $submit (local.get $base) (i32.const 196632) (i32.const 0))
    )

    (func (export "save-rollback-state") (param i64) (result i32)
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 0))
      (i32.const 0)
    )
    (func (export "load-rollback-state") (param i64 i32 i32))
  )

  (core instance $inst (instantiate $m (with "env" (instance
    (export "memory" (memory $mem))
    (export "submit" (func $submit_lower))
  ))))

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

struct SharedRecorder(Arc<Mutex<Vec<CommandRecord>>>);

impl GuestHostCallbacks for SharedRecorder {
    fn on_command_batch(&mut self, commands: Vec<CommandRecord>) -> Result<u32, String> {
        let count = u32::try_from(commands.len()).unwrap_or(u32::MAX);
        self.0.lock().expect("recorder lock").extend(commands);
        Ok(count)
    }

    fn spawn_entity(
        &mut self,
        _mesh: Option<vane_protocol::AssetHash>,
        _shader: Option<vane_protocol::AssetHash>,
        _pos: [f32; 3],
        _rot: [f32; 4],
        _scale: [f32; 3],
    ) -> u64 {
        1
    }
}

#[test]
fn aot_precompile_epoch_interrupt_memory_bomb_rollback_and_nan_determinism() {
    let engine = VaneWasmEngine::new_production().expect("production cranelift engine");
    let wasm_bytes = wat::parse_str(ADVERSARIAL_GUEST_WAT).expect("parse adversarial wat");

    // 1. Cranelift AOT precompile -> deserialize roundtrip
    let cwasm = engine
        .precompile_component(&wasm_bytes)
        .expect("cranelift AOT precompile");
    // SAFETY: `cwasm` was just produced locally by `precompile_component` on this exact engine.
    let component = unsafe { engine.deserialize_precompiled(&cwasm) }.expect("AOT deserialize");

    let mut host = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Client,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    )
    .expect("instantiate client guest");

    // 2. Normal init + tick + rollback save/load roundtrip
    host.init(0xDEAD_BEEF, 20).expect("init");
    host.tick(42, 1.0 / 60.0, 20).expect("normal tick");
    let snap = host.save_rollback_state(7, 20).expect("save rollback");
    assert_eq!(snap.len(), 16);
    assert_eq!(
        u64::from_le_bytes(snap[0..8].try_into().unwrap()),
        0xDEAD_BEEF
    );
    assert_eq!(u32::from_le_bytes(snap[8..12].try_into().unwrap()), 42);
    host.load_rollback_state(7, &snap, 20)
        .expect("load rollback");

    // 3. NaN canonicalization determinism: non-canonical quiet NaN (0x7FC1_2345) -> canonical 0x7FC0_0000
    let nan_bytes = host.save_rollback_state(555, 20).expect("nan test");
    let canonical_bits = u32::from_le_bytes(nan_bytes.try_into().unwrap());
    assert_eq!(
        canonical_bits, 0x7FC0_0000,
        "cranelift_nan_canonicalization must strip non-canonical NaN payloads"
    );

    // 4. Oversized rollback (> 16 KiB) rejected cleanly
    let err = host.save_rollback_state(777, 20).unwrap_err();
    assert!(
        matches!(
            err,
            WasmHostError::RollbackCapExceeded {
                actual: 20_000,
                max: 16_384
            }
        ),
        "expected RollbackCapExceeded, got {err:?}"
    );

    // 5. Infinite-loop guest interrupted deterministically via 1 ms epoch ticker
    let start = Instant::now();
    let loop_err = host.tick(999, 1.0 / 60.0, 10).unwrap_err();
    let elapsed = start.elapsed();
    assert!(
        matches!(loop_err, WasmHostError::EpochInterrupted { budget_ms: 10 }),
        "expected EpochInterrupted, got {loop_err:?}"
    );
    assert!(
        elapsed.as_millis() < 150,
        "epoch interruption took too long: {elapsed:?}"
    );

    // 6. Memory bomb (> 128 MiB) denied by StoreLimitsBuilder without killing host
    let mem_err = host.tick(888, 1.0 / 60.0, 50).unwrap_err();
    assert!(
        matches!(
            mem_err,
            WasmHostError::Runtime(_) | WasmHostError::ResourceLimitExceeded(_)
        ),
        "expected trap/limit error on memory bomb, got {mem_err:?}"
    );
}

#[test]
fn client_guest_cannot_link_server_storage_capability() {
    let engine = VaneWasmEngine::new_production().expect("engine");
    let wasm_bytes = wat::parse_str(STORAGE_IMPORTING_GUEST_WAT).expect("parse storage wat");
    let component = engine.compile_component(&wasm_bytes).expect("compile");

    // Client role MUST reject storage import at instantiation time
    let client_res = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Client,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    );
    assert!(
        matches!(client_res, Err(WasmHostError::UnauthorizedCapability(_))),
        "client role must reject vane:game/storage import"
    );

    // Server role MUST allow storage import
    let server_res = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Server,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    );
    assert!(
        server_res.is_ok(),
        "server role must allow vane:game/storage import: {:?}",
        server_res.err()
    );
}

#[test]
fn batched_command_buffer_flushes_4096_transforms_and_clamps_ui_z_order() {
    let engine = VaneWasmEngine::new_production().expect("engine");
    let wasm_bytes = wat::parse_str(BATCH_THROUGHPUT_GUEST_WAT).expect("parse batch wat");
    let cwasm = engine
        .precompile_component(&wasm_bytes)
        .expect("precompile");
    // SAFETY: `cwasm` was just compiled locally on this engine.
    let component = unsafe { engine.deserialize_precompiled(&cwasm) }.expect("deserialize");

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let mut host = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Client,
        VaneResourceQuotas::default(),
        Box::new(SharedRecorder(Arc::clone(&recorded))),
    )
    .expect("instantiate batch guest");

    // Warm-up tick
    host.tick(0, 1.0 / 60.0, 50).expect("warmup tick");
    recorded.lock().expect("lock").clear();

    // Timed single-FFI-crossing 4,096-transform flush
    let start = Instant::now();
    host.tick(1, 1.0 / 60.0, 50).expect("timed batch tick");
    let elapsed = start.elapsed();

    let cmds = recorded.lock().expect("lock");
    assert_eq!(cmds.len(), 2);
    match &cmds[0] {
        CommandRecord::SetTransforms(ts) => {
            assert_eq!(ts.len(), 4096);
            assert_eq!(ts[0].entity_id, 0);
            assert_eq!(ts[4095].entity_id, 4095);
        }
        other => panic!("expected SetTransforms, got {other:?}"),
    }
    assert_eq!(
        cmds[1],
        CommandRecord::SetUiZOrder {
            node_id: 9,
            clamped_z_order: MAX_GUEST_UI_Z_ORDER
        },
        "guest UI Z-order spoofing must be strictly clamped below host top-camera ceiling"
    );
    eprintln!("[bench] single-FFI 4096-transform command buffer flush completed in {elapsed:?}");
}
