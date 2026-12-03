//! End-to-end OS Supervisor/Worker isolation and red-team escape verification suite.
//!
//! Runs natively on Linux (`memfd_create` + `landlock` + `seccompiler` BPF `TSYNC` + `rlimit`s)
//! and Windows (`StrictLpac` `AppContainer` + `KILL_ON_JOB_CLOSE` Job Object).

use std::path::Path;

use vane_sandbox::{
    JailedWorkerHandle, LoadRollbackReq, SaveRollbackReq, StepTickReq, WorkerInitReq,
    WorkerWireRole,
};
use vane_wasm_host::VaneWasmEngine;

const WORKER_TEST_WAT: &str = r#"
(component
  (core module $m
    (memory (export "memory") 2)
    (global $seed (mut i64) (i64.const 0))
    (global $tick (mut i32) (i32.const 0))
    (global $bump (mut i32) (i32.const 1024))

    (func (export "cabi_realloc") (param $old i32) (param $old_sz i32) (param $align i32) (param $new_sz i32) (result i32)
      (local $ptr i32)
      (local.set $ptr (global.get $bump))
      (global.set $bump (i32.add (local.get $ptr) (local.get $new_sz)))
      (local.get $ptr)
    )

    (func (export "init") (param $s i64)
      (global.set $seed (local.get $s))
    )

    (func (export "tick") (param $t i32) (param $dt f32)
      (global.set $tick (local.get $t))
      ;; tick 999 => infinite loop to prove epoch interruption still works INSIDE OS jail
      (if (i32.eq (local.get $t) (i32.const 999))
        (then
          (loop $inf
            (br $inf)
          )
        )
      )
    )

    (func (export "save-rollback-state") (param $entity i64) (result i32)
      (i64.store (i32.const 64) (global.get $seed))
      (i32.store (i32.const 72) (global.get $tick))
      (i32.store (i32.const 0) (i32.const 64))
      (i32.store (i32.const 4) (i32.const 12))
      (i32.const 0)
    )

    (func (export "load-rollback-state") (param $entity i64) (param $ptr i32) (param $len i32)
      (if (i32.ge_u (local.get $len) (i32.const 12))
        (then
          (global.set $seed (i64.load (local.get $ptr)))
          (global.set $tick (i32.load (i32.add (local.get $ptr) (i32.const 8))))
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

fn compile_test_cwasm() -> Vec<u8> {
    let engine = VaneWasmEngine::new_production().expect("production cranelift engine");
    let wasm = wat::parse_str(WORKER_TEST_WAT).expect("parse worker test wat");
    engine
        .precompile_component(&wasm)
        .expect("precompile worker component")
}

fn default_init_req() -> WorkerInitReq {
    WorkerInitReq {
        world_seed: 0x1234_5678_9ABC_DEF0,
        role: WorkerWireRole::Server,
        max_rollback_bytes: 256,
        max_memory_bytes: 64 * 1024 * 1024,
        init_budget_ms: 50,
    }
}

#[test]
fn jailed_worker_executes_aot_ticks_rollback_and_epoch_interrupt() {
    let worker_bin = Path::new(env!("CARGO_BIN_EXE_vane_sandbox_worker_probe"));
    let cwasm = compile_test_cwasm();

    let mut worker = JailedWorkerHandle::spawn(worker_bin, &cwasm, &default_init_req())
        .expect("spawn OS-jailed worker");

    let report = worker.jail_report().clone();
    eprintln!("[jail-report] {report:?}");
    assert!(
        report.fs_net_jail_active,
        "FS/network kernel jail must be active: {report:?}"
    );
    assert!(
        report.syscall_or_job_jail_active,
        "seccomp/Job Object jail must be active: {report:?}"
    );
    assert!(report.rlimits_active, "resource limits must be active");

    // Step deterministic ticks inside the locked-down OS Worker.
    let t1 = worker
        .step_tick(&StepTickReq {
            tick_index: 10,
            dt_secs: 1.0 / 60.0,
            budget_ms: 20,
        })
        .expect("tick 10");
    assert!(t1.ok, "tick 10 failed: {:?}", t1.error);

    let snap = worker
        .save_rollback_state(&SaveRollbackReq {
            entity_id: 1,
            budget_ms: 20,
        })
        .expect("save rollback");
    assert!(snap.error.is_none());
    assert_eq!(snap.bytes.len(), 12);
    assert_eq!(
        u64::from_le_bytes(snap.bytes[0..8].try_into().unwrap()),
        0x1234_5678_9ABC_DEF0
    );
    assert_eq!(
        u32::from_le_bytes(snap.bytes[8..12].try_into().unwrap()),
        10
    );

    // Advance tick then restore tick 10 snapshot.
    worker
        .step_tick(&StepTickReq {
            tick_index: 11,
            dt_secs: 1.0 / 60.0,
            budget_ms: 20,
        })
        .expect("tick 11");
    worker
        .load_rollback_state(&LoadRollbackReq {
            entity_id: 1,
            bytes: snap.bytes,
            budget_ms: 20,
        })
        .expect("load rollback");

    let restored = worker
        .save_rollback_state(&SaveRollbackReq {
            entity_id: 1,
            budget_ms: 20,
        })
        .expect("verify restored rollback");
    assert_eq!(
        u32::from_le_bytes(restored.bytes[8..12].try_into().unwrap()),
        10
    );

    // Prove 1 ms epoch interruption still fires cleanly AFTER seccomp/LPAC lockdown!
    let inf = worker
        .step_tick(&StepTickReq {
            tick_index: 999,
            dt_secs: 1.0 / 60.0,
            budget_ms: 10,
        })
        .expect("epoch interrupt response");
    assert!(
        !inf.ok,
        "infinite loop tick 999 must fail via epoch interrupt"
    );
    assert!(
        inf.error.as_deref().unwrap_or("").contains("epoch"),
        "expected epoch error, got {:?}",
        inf.error
    );

    worker.shutdown();
}

#[cfg(feature = "red-team-probes")]
#[test]
fn red_team_escape_suite_blocked_by_os_worker_jail() {
    use vane_sandbox::EscapeProbeKind;

    let worker_bin = Path::new(env!("CARGO_BIN_EXE_vane_sandbox_worker_probe"));
    let cwasm = compile_test_cwasm();

    // Create a real host secret file owned by the Supervisor outside any jail/AppContainer profile,
    // verify the Supervisor CAN read it (positive control), then prove the jailed Worker CANNOT!
    let secret_path = std::env::temp_dir().join(format!(
        "vane-supervisor-host-secret-{}.txt",
        std::process::id()
    ));
    std::fs::write(&secret_path, b"VANE_SUPERVISOR_HOST_SECRET_V1")
        .expect("create host secret fixture");
    assert_eq!(
        std::fs::read(&secret_path).expect("supervisor control read"),
        b"VANE_SUPERVISOR_HOST_SECRET_V1"
    );

    let mut probes = vec![
        EscapeProbeKind::ReadHostFile(secret_path.to_string_lossy().into_owned()),
        EscapeProbeKind::OpenTcpSocket,
        EscapeProbeKind::SpawnShell,
        EscapeProbeKind::WriteTempFile,
    ];
    #[cfg(target_os = "linux")]
    probes.push(EscapeProbeKind::ReadHostFile("/etc/passwd".to_owned()));

    for probe in &probes {
        // Spawn a fresh jailed Worker per probe because on Linux `SECCOMP_RET_KILL_PROCESS`
        // kills the Worker instantaneously upon attempting the forbidden syscall!
        let mut worker = JailedWorkerHandle::spawn(worker_bin, &cwasm, &default_init_req())
            .expect("spawn fresh jailed worker for probe");

        match worker.run_escape_probe(probe) {
            Ok(res) => {
                eprintln!("[red-team] {probe:?} -> OS denied cleanly: {}", res.detail);
                assert!(
                    res.blocked,
                    "SECURITY FAILURE: escape probe {probe:?} was NOT blocked: {}",
                    res.detail
                );
            }
            Err(err) => {
                // On Linux, `seccompiler` kills the entire Worker with SIGSYS immediately,
                // severing the IPC socketpair with UnexpectedEof — the strongest possible defense.
                eprintln!("[red-team] {probe:?} -> Worker HARD-KILLED by kernel: {err}");
            }
        }
        worker.shutdown();
    }

    let _ = std::fs::remove_file(&secret_path);
}

#[test]
fn dropping_supervisor_handle_terminates_worker_within_100ms() {
    use std::time::{Duration, Instant};

    let worker_bin = Path::new(env!("CARGO_BIN_EXE_vane_sandbox_worker_probe"));
    let cwasm = compile_test_cwasm();

    let worker = JailedWorkerHandle::spawn(worker_bin, &cwasm, &default_init_req())
        .expect("spawn jailed worker");
    let pid = worker.pid();
    assert!(pid > 0, "worker must report valid OS PID");

    let start = Instant::now();
    drop(worker);
    let drop_elapsed = start.elapsed();

    #[cfg(target_os = "linux")]
    {
        // Confirm kernel has reaped PID and no lingering worker process remains.
        let proc_dir = format!("/proc/{pid}");
        assert!(
            !Path::new(&proc_dir).exists(),
            "linux jailed worker PID {pid} must be reaped immediately upon Supervisor drop"
        );
    }

    assert!(
        drop_elapsed < Duration::from_millis(100),
        "Supervisor drop must terminate & reap Worker within < 100 ms (took {drop_elapsed:?})"
    );
}
