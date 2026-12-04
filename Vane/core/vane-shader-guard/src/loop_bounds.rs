//! Conservative static loop-bound & nesting-depth prover operating on `naga 30.0.2` IR.
//!
//! Security contract (Trigger 9A):
//! - Every `Statement::Loop` in an untrusted WGSL/WESL shader MUST prove a static iteration upper
//!   bound `<= MAX_LOOP_ITERATIONS` (`128`) and nesting depth `<= MAX_LOOP_NESTING_DEPTH` (`3`).
//! - Any loop whose induction variable is uninitialized with a known constant, mutated across
//!   nested conditional blocks in an unprovable way, stepped by a non-constant or wrong-sign
//!   delta, or compared against a non-constant bound is **conservatively rejected**.

use std::collections::HashMap;

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, Module, Statement,
    UnaryOperator,
};

use crate::ShaderGuardError;

/// Maximum proven iteration count allowed for any single loop in an untrusted creator shader.
pub const MAX_LOOP_ITERATIONS: u32 = 128;

/// Maximum permitted loop nesting depth in an untrusted creator shader (`1..=3` allowed; `4+` rejected).
pub const MAX_LOOP_NESTING_DEPTH: u32 = 3;

/// Summary of static loop analysis across a Naga [`Function`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionLoopReport {
    /// Deepest observed loop nesting level (`0` if loop-free).
    pub max_nesting_depth: u32,
    /// Largest proven single-loop iteration bound observed.
    pub max_loop_iterations: u32,
    /// Map from loop index (pre-order walk order) to its proven static upper bound.
    pub loop_bounds: Vec<u32>,
}

/// Evaluates constant integer expressions (`i64`) inside a Naga [`Function`] / [`Module`].
fn eval_const_int(module: &Module, func: &Function, expr: Handle<Expression>) -> Option<i64> {
    match func.expressions[expr] {
        Expression::Literal(lit) => literal_to_i64(lit),
        Expression::Constant(handle) => {
            eval_global_const_int(module, module.constants[handle].init)
        }
        Expression::Unary {
            op: UnaryOperator::Negate,
            expr: inner,
        } => eval_const_int(module, func, inner)?.checked_neg(),
        Expression::Binary { op, left, right } => {
            let l = eval_const_int(module, func, left)?;
            let r = eval_const_int(module, func, right)?;
            eval_int_binop(op, l, r)
        }
        Expression::As {
            expr: inner,
            kind: naga::ScalarKind::Sint | naga::ScalarKind::Uint,
            ..
        } => eval_const_int(module, func, inner),
        _ => None,
    }
}

fn eval_global_const_int(module: &Module, expr: Handle<Expression>) -> Option<i64> {
    match module.global_expressions[expr] {
        Expression::Literal(lit) => literal_to_i64(lit),
        Expression::Constant(handle) => {
            eval_global_const_int(module, module.constants[handle].init)
        }
        Expression::Unary {
            op: UnaryOperator::Negate,
            expr: inner,
        } => eval_global_const_int(module, inner)?.checked_neg(),
        Expression::Binary { op, left, right } => {
            let l = eval_global_const_int(module, left)?;
            let r = eval_global_const_int(module, right)?;
            eval_int_binop(op, l, r)
        }
        Expression::ZeroValue(_) => Some(0),
        _ => None,
    }
}

fn literal_to_i64(lit: Literal) -> Option<i64> {
    match lit {
        Literal::I32(v) => Some(i64::from(v)),
        Literal::U32(v) => Some(i64::from(v)),
        Literal::I64(v) | Literal::AbstractInt(v) => Some(v),
        Literal::U64(v) => i64::try_from(v).ok(),
        _ => None,
    }
}

fn eval_int_binop(op: BinaryOperator, l: i64, r: i64) -> Option<i64> {
    match op {
        BinaryOperator::Add => l.checked_add(r),
        BinaryOperator::Subtract => l.checked_sub(r),
        BinaryOperator::Multiply => l.checked_mul(r),
        BinaryOperator::Divide => {
            if r == 0 {
                None
            } else {
                l.checked_div(r)
            }
        }
        _ => None,
    }
}

/// Tracks known constant values of local integer variables prior to encountering a loop.
#[derive(Debug, Clone, Default)]
struct LocalConstEnv {
    values: HashMap<Handle<LocalVariable>, Option<i64>>,
}

impl LocalConstEnv {
    fn seed_from_function(module: &Module, func: &Function) -> Self {
        let mut env = Self::default();
        for (handle, local) in func.local_variables.iter() {
            let init = local
                .init
                .and_then(|init_expr| eval_const_int(module, func, init_expr));
            env.values.insert(handle, init);
        }
        env
    }

    fn record_store(
        &mut self,
        func: &Function,
        pointer: Handle<Expression>,
        value: Handle<Expression>,
        module: &Module,
    ) {
        if let Expression::LocalVariable(var) = func.expressions[pointer] {
            let val = eval_const_int(module, func, value);
            self.values.insert(var, val);
        }
    }

    fn invalidate_mutated_in_block(&mut self, func: &Function, block: &Block) {
        for stmt in block {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if let Expression::LocalVariable(var) = func.expressions[*pointer] {
                        self.values.insert(var, None);
                    }
                }
                Statement::Block(b) => self.invalidate_mutated_in_block(func, b),
                Statement::If { accept, reject, .. } => {
                    self.invalidate_mutated_in_block(func, accept);
                    self.invalidate_mutated_in_block(func, reject);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        self.invalidate_mutated_in_block(func, &c.body);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.invalidate_mutated_in_block(func, body);
                    self.invalidate_mutated_in_block(func, continuing);
                }
                _ => {}
            }
        }
    }
}

/// Analyzes and enforces static loop bounds (`<= 128`) and nesting depth (`<= 3`) across `func`.
///
/// # Errors
/// Returns [`ShaderGuardError`] if any loop exceeds nesting depth `3`, proves `> 128` iterations,
/// or cannot be statically bounded.
pub fn analyze_function_loops(
    module: &Module,
    func: &Function,
    fn_name: &str,
) -> Result<FunctionLoopReport, ShaderGuardError> {
    let mut env = LocalConstEnv::seed_from_function(module, func);
    let mut report = FunctionLoopReport::default();
    walk_block(module, func, fn_name, &func.body, 0, &mut env, &mut report)?;
    Ok(report)
}

#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive Naga Statement traversal for conservative loop-bound & nesting proofs"
)]
fn walk_block(
    module: &Module,
    func: &Function,
    fn_name: &str,
    block: &Block,
    depth: u32,
    env: &mut LocalConstEnv,
    report: &mut FunctionLoopReport,
) -> Result<(), ShaderGuardError> {
    for stmt in block {
        match stmt {
            Statement::Store { pointer, value } => {
                env.record_store(func, *pointer, *value, module);
            }
            Statement::Block(inner) => {
                walk_block(module, func, fn_name, inner, depth, env, report)?;
            }
            Statement::If { accept, reject, .. } => {
                let mut accept_env = env.clone();
                walk_block(
                    module,
                    func,
                    fn_name,
                    accept,
                    depth,
                    &mut accept_env,
                    report,
                )?;
                let mut reject_env = env.clone();
                walk_block(
                    module,
                    func,
                    fn_name,
                    reject,
                    depth,
                    &mut reject_env,
                    report,
                )?;
                env.invalidate_mutated_in_block(func, accept);
                env.invalidate_mutated_in_block(func, reject);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    let mut case_env = env.clone();
                    walk_block(
                        module,
                        func,
                        fn_name,
                        &case.body,
                        depth,
                        &mut case_env,
                        report,
                    )?;
                    env.invalidate_mutated_in_block(func, &case.body);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let next_depth = depth + 1;
                if next_depth > MAX_LOOP_NESTING_DEPTH {
                    return Err(ShaderGuardError::LoopNestingTooDeep {
                        function: fn_name.to_owned(),
                        depth: next_depth,
                        max_depth: MAX_LOOP_NESTING_DEPTH,
                    });
                }
                report.max_nesting_depth = report.max_nesting_depth.max(next_depth);

                let bound = prove_loop_upper_bound(
                    module, func, fn_name, body, continuing, *break_if, env,
                )?;
                if bound > MAX_LOOP_ITERATIONS {
                    return Err(ShaderGuardError::LoopBoundExceeded {
                        function: fn_name.to_owned(),
                        iterations: bound,
                        max_iterations: MAX_LOOP_ITERATIONS,
                    });
                }
                report.max_loop_iterations = report.max_loop_iterations.max(bound);
                report.loop_bounds.push(bound);

                // After verifying this loop, invalidate variables mutated by it before walking
                // inner statements so nested loops cannot rely on stale pre-loop values.
                let mut body_env = env.clone();
                body_env.invalidate_mutated_in_block(func, body);
                body_env.invalidate_mutated_in_block(func, continuing);
                walk_block(
                    module,
                    func,
                    fn_name,
                    body,
                    next_depth,
                    &mut body_env,
                    report,
                )?;
                walk_block(
                    module,
                    func,
                    fn_name,
                    continuing,
                    next_depth,
                    &mut body_env,
                    report,
                )?;

                env.invalidate_mutated_in_block(func, body);
                env.invalidate_mutated_in_block(func, continuing);
            }
            _ => {}
        }
    }
    Ok(())
}

/// Extracted termination predicate: loop CONTINUES while `var <op> limit` holds.
#[derive(Debug, Clone, Copy)]
struct LoopGuard {
    var: Handle<LocalVariable>,
    op: BinaryOperator,
    limit: i64,
}

/// Conservatively proves a finite static iteration upper bound for a Naga `Statement::Loop`.
fn prove_loop_upper_bound(
    module: &Module,
    func: &Function,
    fn_name: &str,
    body: &Block,
    continuing: &Block,
    break_if: Option<Handle<Expression>>,
    env: &LocalConstEnv,
) -> Result<u32, ShaderGuardError> {
    let guard = extract_header_guard(module, func, body)
        .or_else(|| break_if.and_then(|expr| extract_break_if_guard(module, func, expr)))
        .ok_or_else(|| ShaderGuardError::UnboundedLoop {
            function: fn_name.to_owned(),
            reason: "no statically provable constant termination guard found".to_owned(),
        })?;

    let init_val = env
        .values
        .get(&guard.var)
        .copied()
        .flatten()
        .ok_or_else(|| ShaderGuardError::UnboundedLoop {
            function: fn_name.to_owned(),
            reason:
                "loop induction variable does not have a statically known constant initial value"
                    .to_owned(),
        })?;

    // Check every mutation of `guard.var` across BOTH `body` and `continuing`.
    // Reject if mutated conditionally inside nested blocks, or mutated more than once, or with
    // non-constant / non-monotonic step!
    let mut step_sum = 0i64;
    let mut mutation_count = 0u32;

    collect_direct_induction_steps(
        module,
        func,
        body,
        guard.var,
        &mut step_sum,
        &mut mutation_count,
    )
    .map_err(|reason| ShaderGuardError::UnboundedLoop {
        function: fn_name.to_owned(),
        reason,
    })?;
    collect_direct_induction_steps(
        module,
        func,
        continuing,
        guard.var,
        &mut step_sum,
        &mut mutation_count,
    )
    .map_err(|reason| ShaderGuardError::UnboundedLoop {
        function: fn_name.to_owned(),
        reason,
    })?;

    if mutation_count == 0 || step_sum == 0 {
        return Err(ShaderGuardError::UnboundedLoop {
            function: fn_name.to_owned(),
            reason:
                "loop induction variable is not monotonically updated by a non-zero constant step"
                    .to_owned(),
        });
    }

    compute_iteration_bound(init_val, guard.op, guard.limit, step_sum).ok_or_else(|| {
        ShaderGuardError::UnboundedLoop {
            function: fn_name.to_owned(),
            reason: format!(
                "induction step ({step_sum}) does not monotonically converge from init ({init_val}) toward limit ({})",
                guard.limit
            ),
        }
    })
}

/// Extracts Naga's lowered `for`/`while` header guard:
/// `if (cond) {} else { break; }` OR `if (!cond) { break; } else {}` at the start of `body`.
fn extract_header_guard(module: &Module, func: &Function, body: &Block) -> Option<LoopGuard> {
    for stmt in body {
        match stmt {
            Statement::Emit(_) => {}
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                if block_is_unconditional_break(reject) && !block_contains_break(accept) {
                    return parse_continue_predicate(module, func, *condition, false);
                }
                if block_is_unconditional_break(accept) && !block_contains_break(reject) {
                    return parse_continue_predicate(module, func, *condition, true);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Extracts a guard from WGSL `continuing { break if expr; }` (negated because `break_if` breaks
/// when TRUE, so the loop continues while `!expr`).
fn extract_break_if_guard(
    module: &Module,
    func: &Function,
    break_if_expr: Handle<Expression>,
) -> Option<LoopGuard> {
    parse_continue_predicate(module, func, break_if_expr, true)
}

fn block_is_unconditional_break(block: &Block) -> bool {
    let mut saw_break = false;
    for stmt in block {
        match stmt {
            Statement::Emit(_) => {}
            Statement::Break => {
                saw_break = true;
            }
            Statement::Block(inner) if block_is_unconditional_break(inner) => {
                saw_break = true;
            }
            _ => return false,
        }
    }
    saw_break
}

fn block_contains_break(block: &Block) -> bool {
    for stmt in block {
        match stmt {
            Statement::Break => return true,
            Statement::Block(inner) if block_contains_break(inner) => return true,
            Statement::If { accept, reject, .. }
                if block_contains_break(accept) || block_contains_break(reject) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Parses a boolean comparison expression into a normalized `var <op> limit` continue predicate.
fn parse_continue_predicate(
    module: &Module,
    func: &Function,
    expr: Handle<Expression>,
    negated: bool,
) -> Option<LoopGuard> {
    match func.expressions[expr] {
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: inner,
        } => parse_continue_predicate(module, func, inner, !negated),
        Expression::Binary { op, left, right } => {
            let eff_op = if negated { negate_cmp(op)? } else { op };
            if let Some(var) = extract_loaded_local(func, left)
                && let Some(limit) = eval_const_int(module, func, right)
            {
                return Some(LoopGuard {
                    var,
                    op: eff_op,
                    limit,
                });
            }
            if let Some(var) = extract_loaded_local(func, right)
                && let Some(limit) = eval_const_int(module, func, left)
            {
                return Some(LoopGuard {
                    var,
                    op: flip_cmp(eff_op)?,
                    limit,
                });
            }
            None
        }
        _ => None,
    }
}

const fn negate_cmp(op: BinaryOperator) -> Option<BinaryOperator> {
    match op {
        BinaryOperator::Less => Some(BinaryOperator::GreaterEqual),
        BinaryOperator::LessEqual => Some(BinaryOperator::Greater),
        BinaryOperator::Greater => Some(BinaryOperator::LessEqual),
        BinaryOperator::GreaterEqual => Some(BinaryOperator::Less),
        BinaryOperator::Equal => Some(BinaryOperator::NotEqual),
        BinaryOperator::NotEqual => Some(BinaryOperator::Equal),
        _ => None,
    }
}

const fn flip_cmp(op: BinaryOperator) -> Option<BinaryOperator> {
    match op {
        BinaryOperator::Less => Some(BinaryOperator::Greater),
        BinaryOperator::LessEqual => Some(BinaryOperator::GreaterEqual),
        BinaryOperator::Greater => Some(BinaryOperator::Less),
        BinaryOperator::GreaterEqual => Some(BinaryOperator::LessEqual),
        BinaryOperator::Equal => Some(BinaryOperator::Equal),
        BinaryOperator::NotEqual => Some(BinaryOperator::NotEqual),
        _ => None,
    }
}

fn extract_loaded_local(
    func: &Function,
    expr: Handle<Expression>,
) -> Option<Handle<LocalVariable>> {
    match func.expressions[expr] {
        Expression::Load { pointer } => match func.expressions[pointer] {
            Expression::LocalVariable(var) => Some(var),
            _ => None,
        },
        _ => None,
    }
}

/// Scans `block` for updates to `var`.
///
/// Conservative rule (Trigger 9A):
/// - Direct top-level `var = var + C` / `var = var - C` updates accumulate into `step_sum`.
/// - ANY store to `var` inside a nested `If`, `Switch`, or inner `Loop` is immediately rejected
///   as an unprovable conditional mutation!
fn collect_direct_induction_steps(
    module: &Module,
    func: &Function,
    block: &Block,
    var: Handle<LocalVariable>,
    step_sum: &mut i64,
    mutation_count: &mut u32,
) -> Result<(), String> {
    for stmt in block {
        match stmt {
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(target) = func.expressions[*pointer]
                    && target == var
                {
                    let delta =
                        extract_affine_step(module, func, *value, var).ok_or_else(|| {
                            "induction variable updated with non-constant or non-linear expression"
                                .to_owned()
                        })?;
                    *step_sum = step_sum
                        .checked_add(delta)
                        .ok_or_else(|| "induction step overflow".to_owned())?;
                    *mutation_count += 1;
                }
            }
            Statement::Block(inner) => {
                collect_direct_induction_steps(module, func, inner, var, step_sum, mutation_count)?;
            }
            Statement::If { accept, reject, .. } => {
                if block_mutates_var(func, accept, var) || block_mutates_var(func, reject, var) {
                    return Err(
                        "induction variable is mutated inside a conditional branch".to_owned()
                    );
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_mutates_var(func, &c.body, var)) {
                    return Err("induction variable is mutated inside a switch case".to_owned());
                }
            }
            Statement::Loop {
                body: inner_body,
                continuing: inner_cont,
                ..
            } if block_mutates_var(func, inner_body, var)
                || block_mutates_var(func, inner_cont, var) =>
            {
                return Err("induction variable is mutated inside a nested loop".to_owned());
            }
            _ => {}
        }
    }
    Ok(())
}

fn block_mutates_var(func: &Function, block: &Block, var: Handle<LocalVariable>) -> bool {
    for stmt in block {
        match stmt {
            Statement::Store { pointer, .. } if matches!(func.expressions[*pointer], Expression::LocalVariable(v) if v == var) =>
            {
                return true;
            }
            Statement::Block(b) if block_mutates_var(func, b, var) => return true,
            Statement::If { accept, reject, .. }
                if block_mutates_var(func, accept, var) || block_mutates_var(func, reject, var) =>
            {
                return true;
            }
            Statement::Switch { cases, .. }
                if cases.iter().any(|c| block_mutates_var(func, &c.body, var)) =>
            {
                return true;
            }
            Statement::Loop {
                body, continuing, ..
            } if block_mutates_var(func, body, var) || block_mutates_var(func, continuing, var) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Extracts `delta` from `var + C`, `C + var`, or `var - C`.
fn extract_affine_step(
    module: &Module,
    func: &Function,
    expr: Handle<Expression>,
    var: Handle<LocalVariable>,
) -> Option<i64> {
    let Expression::Binary { op, left, right } = func.expressions[expr] else {
        return None;
    };
    match op {
        BinaryOperator::Add => {
            if extract_loaded_local(func, left) == Some(var) {
                eval_const_int(module, func, right)
            } else if extract_loaded_local(func, right) == Some(var) {
                eval_const_int(module, func, left)
            } else {
                None
            }
        }
        BinaryOperator::Subtract => {
            if extract_loaded_local(func, left) == Some(var) {
                eval_const_int(module, func, right)?.checked_neg()
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Computes exact upper-bound iteration count when `init` steps monotonically by `step` while
/// `val <op> limit` holds. Returns `None` if the loop diverges or wraps.
fn compute_iteration_bound(init: i64, op: BinaryOperator, limit: i64, step: i64) -> Option<u32> {
    let iters: i128 = match op {
        BinaryOperator::Less if step > 0 => {
            if init >= limit {
                0
            } else {
                let span = i128::from(limit) - i128::from(init);
                let s = i128::from(step);
                (span + s - 1) / s
            }
        }
        BinaryOperator::LessEqual if step > 0 => {
            if init > limit {
                0
            } else {
                let span = i128::from(limit) - i128::from(init) + 1;
                let s = i128::from(step);
                (span + s - 1) / s
            }
        }
        BinaryOperator::Greater if step < 0 => {
            if init <= limit {
                0
            } else {
                let span = i128::from(init) - i128::from(limit);
                let s = i128::from(-step);
                (span + s - 1) / s
            }
        }
        BinaryOperator::GreaterEqual if step < 0 => {
            if init < limit {
                0
            } else {
                let span = i128::from(init) - i128::from(limit) + 1;
                let s = i128::from(-step);
                (span + s - 1) / s
            }
        }
        BinaryOperator::NotEqual if step > 0 && init <= limit => {
            let span = i128::from(limit) - i128::from(init);
            let s = i128::from(step);
            if span % s == 0 {
                span / s
            } else {
                return None;
            }
        }
        BinaryOperator::NotEqual if step < 0 && init >= limit => {
            let span = i128::from(init) - i128::from(limit);
            let s = i128::from(-step);
            if span % s == 0 {
                span / s
            } else {
                return None;
            }
        }
        _ => return None,
    };

    u32::try_from(iters).ok()
}
