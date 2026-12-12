// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statements that become plain scalar ones before any emitter reads them (ROADMAP row 9h): unpopped's own rewrite
//! turns `LetGroup`, `AssignGroup`, `StoreAggregate` and an aggregate's `Field` reads into `Let`, `Assign` and `Store`,
//! `matvec` turns `MatVec` into a scalar loop, `bindless` turns a buffer selected by a handle into branches on the
//! handle, and `Sleep` is dropped (it orders nothing and promises no duration).

use std::borrow::Cow;

use unpopped::backend::LowerError;
use unpopped::kernel::{Block, KernelFn, Module, Stmt, check_kernel};

use crate::{bindless, matvec};

/// `kernel` with every such statement rewritten; `kernel` itself when it has none.
///
/// A kernel that is rewritten is checked **as written** first, so the rewrite cannot hide what the checker refuses.
///
/// # Errors
///
/// [`LowerError::UnsupportedKernel`] when the kernel has such a statement and `check_kernel` refuses it.
pub fn rewrite_statements(kernel: &KernelFn) -> Result<Cow<'_, KernelFn>, LowerError> {
    let rewritten = rewritten(kernel);
    if matches!(rewritten, Cow::Owned(_)) {
        check_kernel(kernel).map_err(|e| LowerError::UnsupportedKernel {
            detail: format!("check_kernel refused kernel `{}`: {e:?}", kernel.name),
        })?;
    }
    Ok(rewritten)
}

/// [`rewrite_statements`] for every function of `m`, which `check_module` has already accepted.
#[must_use]
pub fn rewrite_module_statements(m: &Module) -> Cow<'_, Module> {
    let mut out = Cow::Borrowed(m);
    for (i, f) in m.fns.iter().enumerate() {
        if let Cow::Owned(f) = rewritten(f) {
            out.to_mut().fns[i] = f;
        }
    }
    out
}

fn rewritten(kernel: &KernelFn) -> Cow<'_, KernelFn> {
    let resolved = kernel.resolve_aggregates();
    let mut expanded = resolved.as_ref().clone();
    let mut body = std::mem::take(&mut expanded.body);
    let slept = drop_sleeps(&mut body);
    let selected = bindless::expand_in(&mut body, &mut expanded);
    // `|`, not `||`: every rewrite must run.
    if !(slept | selected | matvec::expand_in(&mut body, &mut expanded)) {
        return resolved;
    }
    expanded.body = body;
    Cow::Owned(expanded)
}

/// Remove every `Sleep` of `b`; whether there was one.
fn drop_sleeps(b: &mut Block) -> bool {
    let before = b.0.len();
    b.0.retain(|st| !matches!(st, Stmt::Sleep { .. }));
    let mut dropped = b.0.len() != before;
    for st in &mut b.0 {
        match st {
            Stmt::If { then, els, .. } => dropped |= drop_sleeps(then) | drop_sleeps(els),
            Stmt::For { body, .. } | Stmt::While { body, .. } => dropped |= drop_sleeps(body),
            _ => {}
        }
    }
    dropped
}
