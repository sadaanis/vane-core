//! Static WGSL/WESL shader complexity guardrails (`naga 30.0.2` + `wesl 0.6.0`) and durable
//! `wgpu::DeviceLost` (`redb 5.0.1`) quarantine store for Project Vane.
//!
//! Enforced identically at Vane VANTAGE publish time and Vane Client pipeline creation so
//! untrusted creator shaders cannot trigger GPU driver hangs (TDR) or starve frame budgets.

pub mod ir_analyzer;
pub mod loop_bounds;
pub mod quarantine;
pub mod sample_counter;

use thiserror::Error;

pub use ir_analyzer::{
    DEFAULT_VRAM_BUDGET_BYTES, MAX_COMPUTE_WORKGROUPS_PER_FRAME, MAX_DRAW_CALLS_PER_FRAME,
    MAX_FULLSCREEN_POST_PASSES, PipelineBudgetSpec, ShaderSourceKind, ShaderValidationReport,
    clamp_compute_dispatch, scaled_vram_budget_bytes, validate_pipeline_budget,
    validate_untrusted_shader,
};
pub use loop_bounds::{
    FunctionLoopReport, MAX_LOOP_ITERATIONS, MAX_LOOP_NESTING_DEPTH, analyze_function_loops,
};
pub use quarantine::{
    DeviceLostEvent, DeviceLostTrap, QuarantineIncident, QuarantineRecord, ShaderQuarantineStore,
};
pub use sample_counter::{MAX_FRAGMENT_IMAGE_SAMPLES, enforce_fragment_sample_budget};

/// Errors produced by static WGSL/WESL complexity analysis or quarantine persistence.
#[derive(Debug, Error)]
pub enum ShaderGuardError {
    /// WESL compilation to WGSL failed.
    #[error("WESL compile failed: {0}")]
    WeslCompileFailed(String),
    /// WGSL frontend parsing failed.
    #[error("WGSL parse failed: {0}")]
    ParseFailed(String),
    /// Naga semantic validation failed.
    #[error("Naga validation failed: {0}")]
    NagaValidationFailed(String),
    /// A loop could not be conservatively proven to terminate with a static constant bound.
    #[error("unbounded or unprovable loop in `{function}`: {reason}")]
    UnboundedLoop {
        /// Function or entry-point name.
        function: String,
        /// Conservative prover explanation.
        reason: String,
    },
    /// A loop's proven static iteration count exceeded `MAX_LOOP_ITERATIONS` (`128`).
    #[error("loop in `{function}` executes {iterations} iterations (max {max_iterations})")]
    LoopBoundExceeded {
        /// Function or entry-point name.
        function: String,
        /// Proven iteration count.
        iterations: u32,
        /// Hard ceiling (`128`).
        max_iterations: u32,
    },
    /// Loop nesting depth exceeded `MAX_LOOP_NESTING_DEPTH` (`3`).
    #[error("loop nesting depth {depth} in `{function}` exceeds max {max_depth}")]
    LoopNestingTooDeep {
        /// Function or entry-point name.
        function: String,
        /// Observed nesting depth.
        depth: u32,
        /// Hard ceiling (`3`).
        max_depth: u32,
    },
    /// Fragment entry point exceeded `MAX_FRAGMENT_IMAGE_SAMPLES` (`16`).
    #[error(
        "fragment `{entry_point}` performs {samples} static/unrolled ImageSample ops (max {max_samples})"
    )]
    TooManyTextureSamples {
        /// Fragment entry-point name.
        entry_point: String,
        /// Counted static + loop-unrolled sample operations.
        samples: u32,
        /// Hard ceiling (`16`).
        max_samples: u32,
    },
    /// Recursive helper function call cycle detected.
    #[error("recursive function call detected in `{function}`")]
    RecursionForbidden {
        /// Function involved in cycle.
        function: String,
    },
    /// Full-screen post-processing pass count exceeded `3`.
    #[error("requested {passes} full-screen post-processing passes (max {max_passes})")]
    TooManyPostPasses {
        /// Requested pass count.
        passes: u32,
        /// Hard ceiling (`3`).
        max_passes: u32,
    },
    /// Compute workgroup dispatch exceeded `65,535` per frame.
    #[error("requested {workgroups} compute workgroups/frame (max {max_workgroups})")]
    ComputeWorkgroupsExceeded {
        /// Requested total workgroups.
        workgroups: u32,
        /// Hard ceiling (`65,535`).
        max_workgroups: u32,
    },
    /// Draw call count exceeded `4,000` per frame.
    #[error("requested {draw_calls} draw calls/frame (max {max_draw_calls})")]
    DrawCallsExceeded {
        /// Requested draw calls.
        draw_calls: u32,
        /// Hard ceiling (`4,000`).
        max_draw_calls: u32,
    },
    /// Resident VRAM reservation exceeded device ceiling.
    #[error("requested {requested_bytes} bytes VRAM exceeds ceiling {ceiling_bytes} bytes")]
    VramBudgetExceeded {
        /// Requested VRAM bytes.
        requested_bytes: u64,
        /// Configured VRAM ceiling in bytes.
        ceiling_bytes: u64,
    },
    /// Local `redb` quarantine database error.
    #[error("shader quarantine storage error: {0}")]
    QuarantineStorage(String),
}
