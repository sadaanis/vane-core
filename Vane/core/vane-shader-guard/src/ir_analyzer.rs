//! Static WGSL & WESL shader complexity validator built on `naga 30.0.2` and `wesl 0.6.0`.
//!
//! Enforced identically at Studio publish time and Client pipeline creation:
//! - Every loop proves static iteration bound `<= 128` and nesting depth `<= 3`.
//! - Every fragment entry point performs `<= 16` static/loop-unrolled `ImageSample` ops.
//! - Pipeline manifests allow `<= 3` full-screen post-processing passes.
//! - Compute dispatches are clamped `<= 65,535` workgroups/frame; draw calls `<= 4,000`/frame;
//!   VRAM ceiling defaults to `2 GiB` (GPU-scaled).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use vane_protocol::AssetHash;

use crate::ShaderGuardError;
use crate::loop_bounds::{
    FunctionLoopReport, MAX_LOOP_ITERATIONS, MAX_LOOP_NESTING_DEPTH, analyze_function_loops,
};
use crate::sample_counter::{MAX_FRAGMENT_IMAGE_SAMPLES, enforce_fragment_sample_budget};

/// Maximum permitted full-screen post-processing passes per creator world.
pub const MAX_FULLSCREEN_POST_PASSES: u32 = 3;

/// Maximum compute dispatch workgroups allowed per frame (`65,535`).
pub const MAX_COMPUTE_WORKGROUPS_PER_FRAME: u32 = 65_535;

/// Maximum draw calls allowed per frame (`4,000`).
pub const MAX_DRAW_CALLS_PER_FRAME: u32 = 4_000;

/// Default resident VRAM budget ceiling (`2 GiB`).
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Source language of an untrusted creator shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderSourceKind {
    /// Standard WebGPU Shading Language (`.wgsl`).
    Wgsl,
    /// WebGPU Extended Shading Language (`.wesl`, compiled to WGSL via `wesl 0.6.0`).
    Wesl,
}

/// Pipeline-level rendering resource declaration validated alongside shader IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineBudgetSpec {
    /// Number of full-screen post-processing passes requested (`<= 3`).
    pub fullscreen_post_passes: u32,
    /// Compute workgroups requested per frame (clamped/checked `<= 65,535`).
    pub compute_workgroups_per_frame: u32,
    /// Draw calls requested per frame (`<= 4,000`).
    pub draw_calls_per_frame: u32,
    /// Requested VRAM reservation in bytes.
    pub vram_bytes: u64,
}

impl Default for PipelineBudgetSpec {
    fn default() -> Self {
        Self {
            fullscreen_post_passes: 1,
            compute_workgroups_per_frame: 1024,
            draw_calls_per_frame: 1000,
            vram_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Verified static complexity report returned when a shader passes all guardrails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderValidationReport {
    /// Canonical BLAKE3 content hash of the validated shader source.
    pub shader_hash: AssetHash,
    /// Deepest observed loop nesting depth (`<= 3`).
    pub max_loop_nesting: u32,
    /// Largest proven single-loop upper bound (`<= 128`).
    pub max_loop_iterations: u32,
    /// Worst-case static/unrolled `ImageSample` count across fragment entry points (`<= 16`).
    pub max_fragment_samples: u32,
    /// Number of entry points validated.
    pub entry_point_count: usize,
}

/// Clamps a compute dispatch `[x, y, z]` so total workgroups `x * y * z <= 65,535`.
pub fn clamp_compute_dispatch(workgroups: [u32; 3]) -> [u32; 3] {
    let x = workgroups[0].clamp(1, MAX_COMPUTE_WORKGROUPS_PER_FRAME);
    let max_y = (MAX_COMPUTE_WORKGROUPS_PER_FRAME / x).max(1);
    let y = workgroups[1].clamp(1, max_y);
    let max_z = (MAX_COMPUTE_WORKGROUPS_PER_FRAME / (x * y)).max(1);
    let z = workgroups[2].clamp(1, max_z);
    [x, y, z]
}

/// Computes GPU-scaled VRAM ceiling (defaults to `2 GiB`, capped at 50% of adapter VRAM when
/// smaller or scaled up to `4 GiB` on >= 12 GiB discrete GPUs).
pub fn scaled_vram_budget_bytes(adapter_vram_bytes: Option<u64>) -> u64 {
    const ONE_GIB: u64 = 1024 * 1024 * 1024;
    match adapter_vram_bytes {
        Some(total) if total < 4 * ONE_GIB => (total / 2).max(512 * 1024 * 1024),
        Some(total) if total >= 12 * ONE_GIB => 4 * ONE_GIB,
        _ => DEFAULT_VRAM_BUDGET_BYTES,
    }
}

/// Validates a pipeline resource declaration against Project Vane's hard rendering ceilings.
///
/// # Errors
/// Returns [`ShaderGuardError`] if post-passes (`> 3`), draw calls (`> 4,000`), workgroups
/// (`> 65,535`), or VRAM exceed limits.
pub fn validate_pipeline_budget(
    spec: PipelineBudgetSpec,
    vram_ceiling_bytes: u64,
) -> Result<(), ShaderGuardError> {
    if spec.fullscreen_post_passes > MAX_FULLSCREEN_POST_PASSES {
        return Err(ShaderGuardError::TooManyPostPasses {
            passes: spec.fullscreen_post_passes,
            max_passes: MAX_FULLSCREEN_POST_PASSES,
        });
    }
    if spec.compute_workgroups_per_frame > MAX_COMPUTE_WORKGROUPS_PER_FRAME {
        return Err(ShaderGuardError::ComputeWorkgroupsExceeded {
            workgroups: spec.compute_workgroups_per_frame,
            max_workgroups: MAX_COMPUTE_WORKGROUPS_PER_FRAME,
        });
    }
    if spec.draw_calls_per_frame > MAX_DRAW_CALLS_PER_FRAME {
        return Err(ShaderGuardError::DrawCallsExceeded {
            draw_calls: spec.draw_calls_per_frame,
            max_draw_calls: MAX_DRAW_CALLS_PER_FRAME,
        });
    }
    if spec.vram_bytes > vram_ceiling_bytes {
        return Err(ShaderGuardError::VramBudgetExceeded {
            requested_bytes: spec.vram_bytes,
            ceiling_bytes: vram_ceiling_bytes,
        });
    }
    Ok(())
}

/// Compiles WESL (if `kind == ShaderSourceKind::Wesl`) via `wesl 0.6.0` into standard WGSL,
/// parses & validates Naga IR (`naga 30.0.2`), and enforces all static complexity guardrails.
///
/// # Errors
/// Returns [`ShaderGuardError`] if WESL compilation, WGSL parsing, Naga validation, loop bounds
/// (`<= 128`), loop nesting (`<= 3`), recursion, or fragment `ImageSample` (`<= 16`) checks fail.
pub fn validate_untrusted_shader(
    source: &str,
    kind: ShaderSourceKind,
) -> Result<ShaderValidationReport, ShaderGuardError> {
    let shader_hash = AssetHash::hash_bytes(source.as_bytes());

    let wgsl_source = match kind {
        ShaderSourceKind::Wgsl => source.to_owned(),
        ShaderSourceKind::Wesl => compile_wesl_to_wgsl(source)?,
    };

    let module = naga::front::wgsl::parse_str(&wgsl_source)
        .map_err(|err| ShaderGuardError::ParseFailed(err.emit_to_string(&wgsl_source)))?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    validator
        .validate(&module)
        .map_err(|err| ShaderGuardError::NagaValidationFailed(format!("{err:?}")))?;

    let mut helper_reports: Vec<FunctionLoopReport> = Vec::with_capacity(module.functions.len());
    let mut max_loop_nesting = 0u32;
    let mut max_loop_iterations = 0u32;

    for (_handle, func) in module.functions.iter() {
        let name = func.name.as_deref().unwrap_or("<helper>");
        let report = analyze_function_loops(&module, func, name)?;
        max_loop_nesting = max_loop_nesting.max(report.max_nesting_depth);
        max_loop_iterations = max_loop_iterations.max(report.max_loop_iterations);
        helper_reports.push(report);
    }

    let mut entry_reports: Vec<FunctionLoopReport> = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        let report = analyze_function_loops(&module, &ep.function, &ep.name)?;
        max_loop_nesting = max_loop_nesting.max(report.max_nesting_depth);
        max_loop_iterations = max_loop_iterations.max(report.max_loop_iterations);
        entry_reports.push(report);
    }

    debug_assert!(max_loop_nesting <= MAX_LOOP_NESTING_DEPTH);
    debug_assert!(max_loop_iterations <= MAX_LOOP_ITERATIONS);

    let max_fragment_samples =
        enforce_fragment_sample_budget(&module, &entry_reports, &helper_reports)?;
    debug_assert!(max_fragment_samples <= MAX_FRAGMENT_IMAGE_SAMPLES);

    Ok(ShaderValidationReport {
        shader_hash,
        max_loop_nesting,
        max_loop_iterations,
        max_fragment_samples,
        entry_point_count: module.entry_points.len(),
    })
}

/// Compiles a standalone WESL module string to standard WGSL using `wesl 0.6.0`'s virtual resolver.
fn compile_wesl_to_wgsl(source: &str) -> Result<String, ShaderGuardError> {
    let mut resolver = wesl::resolver::VirtualResolver::new();
    let main_path: wesl::syntax::ModulePath = "package::main"
        .parse()
        .map_err(|err| ShaderGuardError::WeslCompileFailed(format!("module path: {err}")))?;
    resolver.add_module(main_path.clone(), source.into());
    let options = wesl::CompileOptions::default();
    let compiled = wesl::compile(&main_path, &options, &resolver)
        .map_err(|err| ShaderGuardError::WeslCompileFailed(err.to_string()))?;
    Ok(compiled.to_string())
}
