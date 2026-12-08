// SPDX-License-Identifier: MIT OR Apache-2.0
//! A [`Module`] with device calls (ROADMAP 8g), mirroring `unpopped-cpu-c`'s `lower_module`: each function the
//! entry reaches is written as a shader function before the entry, callees first.
//!
//! v1: integer (`I32`/`U32`) modules; a callee takes scalars only, has the entry's compute dtype and at most one
//! result. Everything else is a typed refusal.

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::kernel::{Block, Module, ParamKind, Stmt, check_module};
use unpopped_vocab::ElementKind;

use crate::dialect::Dialect;
use crate::scope::{Scope, refuse};
use crate::{declined_by_name_with, scope, stmt};

/// Lower function `entry` of `m`, and every function it calls, to one source.
///
/// # Errors
///
/// [`LowerError::UnsupportedKernel`]: the module does not check, or it uses something not lowered yet.
pub fn lower_module(
    dialect: &dyn Dialect,
    m: &Module,
    entry: u32,
) -> Result<GeneratedKernel, LowerError> {
    // The by-name refusals come first, as in `lower_kernel`.
    for f in &m.fns {
        if let Some(e) = declined_by_name_with(dialect.subgroup_collectives(), dialect.name(), f) {
            return Err(e);
        }
    }
    check_module(m, entry).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_module refused the module: {e:?}"),
    })?;
    let kernel = &m.fns[entry as usize];
    let sc = scope::checked(dialect, kernel)?;
    if sc.float || sc.viewed || !matches!(kernel.compute, ElementKind::I32 | ElementKind::U32) {
        return Err(refuse(
            dialect.name(),
            kernel,
            "device calls are lowered in I32 and U32 kernels without views only",
        ));
    }
    let mut order = Vec::new();
    postorder(m, entry as usize, &mut vec![false; m.fns.len()], &mut order);
    let mut functions = String::new();
    for i in order.into_iter().filter(|&i| i != entry as usize) {
        functions.push_str(&function(dialect, m, i, kernel.compute, &sc)?);
    }
    let mut body = String::new();
    stmt::emit_body(dialect, kernel, &sc, Some(&m.fns), None, &mut body)?;
    let mut out = dialect.prologue_for(&sc.layout(kernel), false);
    let Some(at) = out.find("void main()") else {
        return Err(refuse(
            dialect.name(),
            kernel,
            "device calls are not lowered",
        ));
    };
    out.insert_str(at, &functions);
    out.push_str(&body);
    out.push_str(dialect.epilogue());
    Ok(GeneratedKernel::new(kernel.name.clone(), out))
}

/// Function `i` of `m` as a shader function.
fn function(
    d: &dyn Dialect,
    m: &Module,
    i: usize,
    compute: ElementKind,
    entry: &Scope,
) -> Result<String, LowerError> {
    let f = &m.fns[i];
    let no = |what: &str| refuse(d.name(), f, what);
    if f.compute != compute || f.locals.iter().any(|l| l.lanes != 1 || l.elem != compute) {
        return Err(no(
            "a callee must have the entry's compute dtype in every local",
        ));
    }
    if !f.results.is_empty() {
        return Err(no("a callee with several results is not lowered yet"));
    }
    if scope::uses_subgroup(&f.body) {
        return Err(no("a subgroup id in a callee is not lowered yet"));
    }
    let params = f
        .params
        .iter()
        .map(|p| match p.kind {
            ParamKind::Scalar { local, .. } => Ok(local),
            _ => Err(no(
                "a callee parameter that is not a scalar is not lowered yet",
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let sc = Scope {
        signed: entry.signed,
        narrow: false,
        float: false,
        viewed: false,
        block: entry.block,
        grid: entry.grid,
        buffers: Vec::new(),
        shared: Vec::new(),
        subgroup: false,
        rte: std::cell::RefCell::default(),
        atomic: std::collections::BTreeSet::new(),
        backend: entry.backend,
    };
    let name = format!("fn{i}");
    let Some(mut out) = d.function(
        &name,
        params.len(),
        f.result.is_some(),
        f.locals.len(),
        sc.signed,
    ) else {
        return Err(no("device calls are not lowered"));
    };
    for (a, local) in params.iter().enumerate() {
        out.push_str(&format!("    l{local} = a{a};\n"));
    }
    stmt::emit_body(d, f, &sc, Some(&m.fns), f.result, &mut out)?;
    if let Some(l) = f.result {
        out.push_str(&format!("    return l{l};\n"));
    }
    out.push_str("}\n\n");
    Ok(out)
}

/// The functions `f` reaches, callees before callers (`check_module` refused any cycle).
fn postorder(m: &Module, f: usize, seen: &mut [bool], out: &mut Vec<usize>) {
    if std::mem::replace(&mut seen[f], true) {
        return;
    }
    let mut calls = Vec::new();
    collect_calls(&m.fns[f].body, &mut calls);
    for c in calls {
        postorder(m, c, seen, out);
    }
    out.push(f);
}

fn collect_calls(b: &Block, out: &mut Vec<usize>) {
    for s in &b.0 {
        match s {
            Stmt::Call { callee, .. } => out.push(*callee as usize),
            Stmt::If { then, els, .. } => {
                collect_calls(then, out);
                collect_calls(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_calls(body, out),
            _ => {}
        }
    }
}
