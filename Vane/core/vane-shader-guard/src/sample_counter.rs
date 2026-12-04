//! Static & loop-unrolled `ImageSample` / texture-read counter for untrusted fragment shaders.
//!
//! Enforces `<= MAX_FRAGMENT_IMAGE_SAMPLES` (`16`) per fragment entry point, multiplying any
//! `Expression::ImageSample` inside a loop by that loop's proven static iteration upper bound and
//! summing across helper function calls (while rejecting recursive call cycles).

use std::collections::HashSet;

use naga::{Block, Expression, Function, Handle, Module, ShaderStage, Statement};

use crate::ShaderGuardError;
use crate::loop_bounds::FunctionLoopReport;

/// Hard ceiling on static / loop-unrolled `ImageSample` operations per fragment invocation.
pub const MAX_FRAGMENT_IMAGE_SAMPLES: u32 = 16;

/// Counts static + loop-unrolled `Expression::ImageSample` operations reachable from a fragment
/// entry point and enforces `<= MAX_FRAGMENT_IMAGE_SAMPLES`.
///
/// # Errors
/// Returns [`ShaderGuardError::TooManyTextureSamples`] if the fragment exceeds `16` samples, or
/// [`ShaderGuardError::RecursionForbidden`] if helper function calls form a cycle.
pub fn enforce_fragment_sample_budget(
    module: &Module,
    entry_reports: &[FunctionLoopReport],
    helper_reports: &[FunctionLoopReport],
) -> Result<u32, ShaderGuardError> {
    let mut worst_fragment_samples = 0u32;

    for (idx, ep) in module.entry_points.iter().enumerate() {
        if ep.stage != ShaderStage::Fragment {
            continue;
        }
        let mut loop_cursor = 0usize;
        let mut call_stack = HashSet::new();
        let samples = count_block_samples(
            module,
            &ep.function,
            &ep.function.body,
            &entry_reports[idx].loop_bounds,
            &mut loop_cursor,
            helper_reports,
            &mut call_stack,
        )?;
        if samples > MAX_FRAGMENT_IMAGE_SAMPLES {
            return Err(ShaderGuardError::TooManyTextureSamples {
                entry_point: ep.name.clone(),
                samples,
                max_samples: MAX_FRAGMENT_IMAGE_SAMPLES,
            });
        }
        worst_fragment_samples = worst_fragment_samples.max(samples);
    }

    Ok(worst_fragment_samples)
}

#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive Naga Statement traversal for conservative static ImageSample accounting"
)]
fn count_block_samples(
    module: &Module,
    func: &Function,
    block: &Block,
    loop_bounds: &[u32],
    loop_cursor: &mut usize,
    helper_reports: &[FunctionLoopReport],
    call_stack: &mut HashSet<Handle<Function>>,
) -> Result<u32, ShaderGuardError> {
    let mut total = 0u32;

    for stmt in block {
        match stmt {
            Statement::Emit(range) => {
                for expr_handle in range.clone() {
                    if matches!(
                        func.expressions[expr_handle],
                        Expression::ImageSample { .. }
                    ) {
                        total = total.saturating_add(1);
                    }
                }
            }
            Statement::Block(inner) => {
                let n = count_block_samples(
                    module,
                    func,
                    inner,
                    loop_bounds,
                    loop_cursor,
                    helper_reports,
                    call_stack,
                )?;
                total = total.saturating_add(n);
            }
            Statement::If { accept, reject, .. } => {
                let a = count_block_samples(
                    module,
                    func,
                    accept,
                    loop_bounds,
                    loop_cursor,
                    helper_reports,
                    call_stack,
                )?;
                let r = count_block_samples(
                    module,
                    func,
                    reject,
                    loop_bounds,
                    loop_cursor,
                    helper_reports,
                    call_stack,
                )?;
                // Conservative worst-case path across branches.
                total = total.saturating_add(a.max(r));
            }
            Statement::Switch { cases, .. } => {
                let mut worst_case = 0u32;
                for case in cases {
                    let c = count_block_samples(
                        module,
                        func,
                        &case.body,
                        loop_bounds,
                        loop_cursor,
                        helper_reports,
                        call_stack,
                    )?;
                    worst_case = worst_case.max(c);
                }
                total = total.saturating_add(worst_case);
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                let bound = loop_bounds.get(*loop_cursor).copied().unwrap_or(1);
                *loop_cursor += 1;

                let body_samples = count_block_samples(
                    module,
                    func,
                    body,
                    loop_bounds,
                    loop_cursor,
                    helper_reports,
                    call_stack,
                )?;
                let cont_samples = count_block_samples(
                    module,
                    func,
                    continuing,
                    loop_bounds,
                    loop_cursor,
                    helper_reports,
                    call_stack,
                )?;
                let per_iter = body_samples.saturating_add(cont_samples);
                total = total.saturating_add(per_iter.saturating_mul(bound));
            }
            Statement::Call { function, .. } => {
                if !call_stack.insert(*function) {
                    return Err(ShaderGuardError::RecursionForbidden {
                        function: module.functions[*function]
                            .name
                            .clone()
                            .unwrap_or_else(|| "<unnamed>".to_owned()),
                    });
                }
                let callee = &module.functions[*function];
                let callee_idx = function.index();
                let mut callee_cursor = 0usize;
                let callee_samples = count_block_samples(
                    module,
                    callee,
                    &callee.body,
                    &helper_reports[callee_idx].loop_bounds,
                    &mut callee_cursor,
                    helper_reports,
                    call_stack,
                )?;
                call_stack.remove(function);
                total = total.saturating_add(callee_samples);
            }
            _ => {}
        }
    }

    Ok(total)
}
