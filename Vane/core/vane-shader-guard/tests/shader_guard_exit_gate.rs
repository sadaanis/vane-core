//! Exit Gate 9.1 — Static WGSL/WESL shader complexity guardrails & `wgpu::DeviceLost` quarantine.
//!
//! Verifies:
//! 1. Pathological shaders are 100% statically rejected:
//!    - Infinite loop (`loop {}` / `while (true)` / dynamic uniform bound / conditional induction mutation)
//!    - Loop exceeding `128` iterations (`for (var i = 0; i < 129; i += 1)`)
//!    - Loop nesting depth `4` (`> 3`)
//!    - Fragment shader performing `20` `ImageSample` ops (`> 16`, both unrolled and inside a loop)
//!    - Pipeline manifest requesting `4` full-screen post-processing passes (`> 3`)
//! 2. Valid bounded WGSL and WESL shaders (`<= 128` iterations, nesting `<= 3`, `<= 16` samples) pass.
//! 3. Synthetic `wgpu::DeviceLost` event triggers `DeviceLostTrap`, signals immediate match exit &
//!    Quarantine Modal, and persists the offending shader BLAKE3 hash across `redb` database reopen.

use vane_protocol::AssetHash;
use vane_shader_guard::{
    DEFAULT_VRAM_BUDGET_BYTES, DeviceLostEvent, DeviceLostTrap, MAX_COMPUTE_WORKGROUPS_PER_FRAME,
    PipelineBudgetSpec, ShaderGuardError, ShaderQuarantineStore, ShaderSourceKind,
    clamp_compute_dispatch, validate_pipeline_budget, validate_untrusted_shader,
};

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises every pathological shader class required by Exit Gate 9.1 in one cohesive test"
)]
fn exit_gate_9_1_rejects_all_pathological_shaders_and_budgets() {
    // 1. Infinite loop (no break)
    let infinite_loop = r"
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            var acc: f32 = 0.0;
            loop {
                acc = acc + 0.01;
            }
            return vec4<f32>(acc, 0.0, 0.0, 1.0);
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(infinite_loop, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::UnboundedLoop { .. })
    ));

    // 2. Dynamic / uniform-bounded loop (not statically provable)
    let uniform_bounded = r"
        @group(0) @binding(0) var<uniform> u_count: i32;
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            var acc: f32 = 0.0;
            for (var i: i32 = 0; i < u_count; i = i + 1) {
                acc = acc + 0.1;
            }
            return vec4<f32>(acc, 0.0, 0.0, 1.0);
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(uniform_bounded, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::UnboundedLoop { .. })
    ));

    // 3. Induction variable mutated across a conditional branch (Trigger 9A conservative reject)
    let branch_mutated = r"
        @group(0) @binding(0) var<uniform> flag: i32;
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            var acc: f32 = 0.0;
            for (var i: i32 = 0; i < 32; i = i + 1) {
                if (flag > 0) {
                    i = i - 1;
                }
                acc = acc + 0.1;
            }
            return vec4<f32>(acc, 0.0, 0.0, 1.0);
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(branch_mutated, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::UnboundedLoop { .. })
    ));

    // 4. Loop exceeding 128 iterations (129 -> rejected)
    let over_128 = r"
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            var acc: f32 = 0.0;
            for (var i: i32 = 0; i < 129; i = i + 1) {
                acc = acc + 0.005;
            }
            return vec4<f32>(acc, 0.0, 0.0, 1.0);
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(over_128, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::LoopBoundExceeded {
            iterations: 129,
            max_iterations: 128,
            ..
        })
    ));

    // 5. Loop nesting depth 4 (> 3 -> rejected)
    let depth_4 = r"
        @fragment
        fn fs_main() -> @location(0) vec4<f32> {
            var acc: f32 = 0.0;
            for (var a: i32 = 0; a < 2; a = a + 1) {
                for (var b: i32 = 0; b < 2; b = b + 1) {
                    for (var c: i32 = 0; c < 2; c = c + 1) {
                        for (var d: i32 = 0; d < 2; d = d + 1) {
                            acc = acc + 0.01;
                        }
                    }
                }
            }
            return vec4<f32>(acc, 0.0, 0.0, 1.0);
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(depth_4, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::LoopNestingTooDeep {
            depth: 4,
            max_depth: 3,
            ..
        })
    ));

    // 6. Fragment with 20 ImageSample ops via loop unrolling (10 * 2 = 20 > 16 -> rejected)
    let twenty_samples = r"
        @group(0) @binding(0) var tex: texture_2d<f32>;
        @group(0) @binding(1) var samp: sampler;

        @fragment
        fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            var sum = vec4<f32>(0.0);
            for (var i: i32 = 0; i < 10; i = i + 1) {
                let off = f32(i) * 0.01;
                sum = sum + textureSample(tex, samp, uv + vec2<f32>(off, 0.0));
                sum = sum + textureSample(tex, samp, uv - vec2<f32>(off, 0.0));
            }
            return sum;
        }
    ";
    assert!(matches!(
        validate_untrusted_shader(twenty_samples, ShaderSourceKind::Wgsl),
        Err(ShaderGuardError::TooManyTextureSamples {
            samples: 20,
            max_samples: 16,
            ..
        })
    ));

    // 7. Pipeline budget rejecting 4 full-screen post-processing passes (> 3)
    let four_post = PipelineBudgetSpec {
        fullscreen_post_passes: 4,
        ..Default::default()
    };
    assert!(matches!(
        validate_pipeline_budget(four_post, DEFAULT_VRAM_BUDGET_BYTES),
        Err(ShaderGuardError::TooManyPostPasses {
            passes: 4,
            max_passes: 3
        })
    ));

    // 8. Compute workgroup dispatch clamp <= 65,535
    let clamped = clamp_compute_dispatch([1000, 1000, 10]);
    assert!(clamped[0] * clamped[1] * clamped[2] <= MAX_COMPUTE_WORKGROUPS_PER_FRAME);
}

#[test]
fn exit_gate_9_1_accepts_valid_bounded_wgsl_and_wesl_shaders() {
    let valid_wgsl = r"
        @group(0) @binding(0) var tex: texture_2d<f32>;
        @group(0) @binding(1) var samp: sampler;

        @fragment
        fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            var acc = vec4<f32>(0.0);
            for (var i: i32 = 0; i < 4; i = i + 1) {
                let o = f32(i) * 0.002;
                acc = acc + textureSample(tex, samp, uv + vec2<f32>(o, 0.0));
                acc = acc + textureSample(tex, samp, uv - vec2<f32>(o, 0.0));
            }
            for (var x: i32 = 0; x < 3; x = x + 1) {
                for (var y: i32 = 0; y < 3; y = y + 1) {
                    for (var z: i32 = 0; z < 2; z = z + 1) {
                        acc = acc + vec4<f32>(0.001);
                    }
                }
            }
            return acc;
        }
    ";
    let report = validate_untrusted_shader(valid_wgsl, ShaderSourceKind::Wgsl)
        .expect("bounded WGSL shader should pass");
    assert_eq!(report.max_loop_nesting, 3);
    assert_eq!(report.max_loop_iterations, 4);
    assert_eq!(report.max_fragment_samples, 8);
    assert_eq!(report.entry_point_count, 1);

    // Valid WESL shader compiled through wesl 0.6.0 -> naga 30.0.2
    let shield_wesl_src = r"
        @fragment
        fn fs_shield(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            var glow: f32 = 0.0;
            for (var step: i32 = 0; step < 16; step = step + 1) {
                glow = glow + 0.02 * sin(uv.x * f32(step));
            }
            return vec4<f32>(0.08, 0.72, 0.65, clamp(glow, 0.0, 1.0));
        }
    ";
    let wesl_report = validate_untrusted_shader(shield_wesl_src, ShaderSourceKind::Wesl)
        .expect("bounded WESL shader should pass");
    assert_eq!(wesl_report.max_loop_iterations, 16);
    assert_eq!(wesl_report.max_fragment_samples, 0);
}

#[test]
fn exit_gate_9_1_synthetic_device_lost_persists_quarantine_hash_in_redb() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("shader_quarantine.redb");
    let bad_hash = AssetHash::hash_bytes(b"pathological_tdr_shader_payload");

    {
        let store = ShaderQuarantineStore::open(&db_path).expect("open quarantine redb");
        assert!(!store.is_quarantined(bad_hash).expect("initial check"));

        let trap = DeviceLostTrap::new(store);
        let incident = trap
            .handle_device_lost(&DeviceLostEvent {
                offending_shader: bad_hash,
                world_id: Some("voidbreaker-orbit-01".to_owned()),
                driver_message: "VK_ERROR_DEVICE_LOST (GPU timeout)".to_owned(),
            })
            .expect("handle synthetic wgpu::DeviceLost");

        assert!(incident.exit_match_immediately);
        assert!(incident.open_quarantine_modal);
        assert_eq!(incident.record.shader_hash_hex, bad_hash.to_string());
        assert!(incident.record.reason.contains("VK_ERROR_DEVICE_LOST"));
    }

    // Reopen database from disk to verify ACID durability across process restart.
    let reopened = ShaderQuarantineStore::open(&db_path).expect("reopen quarantine redb");
    assert!(
        reopened.is_quarantined(bad_hash).expect("reopened check"),
        "quarantined shader hash must persist across redb reopen"
    );
    let all = reopened.list_all().expect("list all quarantined");
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].shader_hash_hex, bad_hash.to_string());
}
