//! Integration test proving [`ServerSupervisor`] boots an OS-jailed Worker from raw Wasm,
//! executes deterministic ticks, detects sustained epoch overruns, and automatically recycles
//! the isolated Worker cleanly into a fresh OS PID.

use std::path::PathBuf;

use vane_sandbox::{WorkerInitReq, WorkerWireRole};
use vane_server_app::{ServerSupervisor, SupervisorConfig};

const SUPERVISOR_TEST_WAT: &str = r#"
(component
  (core module $m
    (memory (export "memory") 1)
    (global $tick (mut i32) (i32.const 0))
    (global $bump (mut i32) (i32.const 1024))

    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (local.get $new_sz)))
      (local.get $ptr)
    )

    (func (export "init") (param $s i64))

    (func (export "tick") (param $t i32) (param $dt f32)
      (global.set $tick (local.get $t))
      ;; tick 999 triggers an infinite loop to exercise Supervisor overrun + auto-recycle.
      (if (i32.eq (local.get $t) (i32.const 999))
        (then
          (loop $inf
            (br $inf)
          )
        )
      )
    )

    (func (export "save-rollback-state") (param $entity i64) (result i32)
      (i32.store (i32.const 64) (global.get $tick))
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 4))
      (i32.const 0)
    )

    (func (export "load-rollback-state") (param $entity i64) (param $ptr i32) (param $len i32)
      (if (i32.ge_u (local.get $len) (i32.const 4))
        (then
          (global.set $tick (i32.load (local.get $ptr)))
        )
      )
    )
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

#[test]
fn server_supervisor_recycles_worker_after_sustained_overruns() {
    let wasm = wat::parse_str(SUPERVISOR_TEST_WAT).expect("parse supervisor test wat");
    let config = SupervisorConfig {
        worker_executable: PathBuf::from(env!("CARGO_BIN_EXE_vane_sandbox_worker_probe")),
        tick_budget_ms: 8,
        max_consecutive_overruns: 2,
    };
    let init_req = WorkerInitReq {
        world_seed: 0xDEAD_BEEF_CAFE_BABE,
        role: WorkerWireRole::Server,
        max_rollback_bytes: 256,
        max_memory_bytes: 64 * 1024 * 1024,
        init_budget_ms: 50,
    };

    let mut supervisor =
        ServerSupervisor::start(config, &wasm, init_req).expect("boot server supervisor");
    let initial_pid = supervisor.worker().pid();
    assert_eq!(supervisor.recycle_count(), 0);

    // Normal deterministic tick succeeds.
    let ok_tick = supervisor
        .step_authoritative_tick(1, 1.0 / 60.0)
        .expect("tick 1");
    assert!(ok_tick.ok, "tick 1 must succeed: {:?}", ok_tick.error);
    assert_eq!(supervisor.recycle_count(), 0);

    // First overrun increments counter without recycling yet.
    let overrun1 = supervisor
        .step_authoritative_tick(999, 1.0 / 60.0)
        .expect("overrun tick 1");
    assert!(!overrun1.ok, "infinite loop must trap via epoch deadline");
    assert_eq!(supervisor.recycle_count(), 0);
    assert_eq!(supervisor.worker().pid(), initial_pid);

    // Second consecutive overrun hits `max_consecutive_overruns` -> automatic Worker recycle!
    let overrun2 = supervisor
        .step_authoritative_tick(999, 1.0 / 60.0)
        .expect("overrun tick 2");
    assert!(!overrun2.ok);
    assert_eq!(supervisor.recycle_count(), 1);
    assert_ne!(
        supervisor.worker().pid(),
        initial_pid,
        "recycled jailed Worker must run in a brand-new OS process"
    );

    // Fresh recycled Worker immediately serves healthy ticks again.
    let recovered = supervisor
        .step_authoritative_tick(2, 1.0 / 60.0)
        .expect("tick 2 after recycle");
    assert!(
        recovered.ok,
        "fresh recycled Worker must execute healthy ticks: {:?}",
        recovered.error
    );
}
