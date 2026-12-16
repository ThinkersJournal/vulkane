// SPDX-License-Identifier: MIT OR Apache-2.0
//! A [`Module`] with device calls (ROADMAP 8g), mirroring `unpopped-cpu-c`'s `lower_module`: each function the
//! entry reaches is written as a shader function before the entry, callees first.
//!
//! v1: integer (`I32`/`U32`) modules; a callee takes scalars and flat buffers or arrays of the entry's compute dtype
//! and has no allocation of its own. Everything else is a typed refusal. A callee with several values (`CallTuple`) returns the first and
//! writes the rest to out-parameters where it returns.
//!
//! A shader function cannot take a storage buffer, so a callee is written once for each set of the entry's buffers
//! it is called with (`fn1_0_a1`: function 1 on buffer `b0` and the entry's array `a1`). In an instance, a place on a
//! parameter bound to an array is rewritten to that array ([`instance`]).

use std::collections::BTreeSet;

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::exec::MemorySpace;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BodyText, BufferRole, CallArg, KernelFn, Module, Param, ParamKind, Place, Stmt,
    check_module,
};
use unpopped_vocab::ElementKind;

use crate::dialect::Dialect;
use crate::scope::{Scope, refuse};
use crate::{declined_by_name_with, scope, stmt};

/// The refusal of the first `Stmt::ExternCall` that function `entry` of `m` reaches, naming the declaration and the
/// bodies it has (ROADMAP 8g): no target of this repository has its inline asm or its linked symbol. The `reference`
/// kernel is not substituted, because a call of it would not carry the declared `sync` or `volatile` effects. `m` must
/// pass `check_module`.
pub fn declined_extern(backend: &str, m: &Module, entry: u32) -> Option<LowerError> {
    let callees = reached(m, entry);
    let mut fns = std::iter::once(entry as usize).chain(callees.iter().map(|(i, _)| *i));
    fns.find_map(|i| {
        let f = &m.fns[i];
        let decl = &m.externs[first_extern(&f.body)? as usize];
        let bodies: Vec<String> = decl
            .bodies
            .iter()
            .map(|b| match &b.body {
                BodyText::Symbol { library, symbol } => {
                    format!("{}: symbol `{symbol}` of `{library}`", b.target)
                }
                BodyText::Asm { .. } => format!("{}: inline asm", b.target),
                _ => format!("{}: a body of an unknown kind", b.target),
            })
            .collect();
        let has = if bodies.is_empty() {
            "no body".to_string()
        } else {
            bodies.join(", ")
        };
        Some(refuse(
            backend,
            f,
            format!(
                "an ExternCall of `{}` is not lowered: no equivalent of its body ({has})",
                decl.name
            ),
        ))
    })
}

/// The declaration of the first `Stmt::ExternCall` in `b`.
fn first_extern(b: &Block) -> Option<u32> {
    b.0.iter().find_map(|s| match s {
        Stmt::ExternCall { decl, .. } => Some(*decl),
        Stmt::If { then, els, .. } => first_extern(then).or_else(|| first_extern(els)),
        Stmt::For { body, .. } | Stmt::While { body, .. } => first_extern(body),
        _ => None,
    })
}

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
    if let Some(e) = declined_extern(dialect.name(), m, entry) {
        return Err(e);
    }
    let m = &*crate::rewrite_module_statements(m);
    let kernel = &m.fns[entry as usize];
    let mut sc = scope::checked(dialect, kernel)?;
    if sc.float || sc.viewed || !matches!(kernel.compute, ElementKind::I32 | ElementKind::U32) {
        return Err(refuse(
            dialect.name(),
            kernel,
            "device calls are lowered in I32 and U32 kernels without views only",
        ));
    }
    if sc.index64 {
        return Err(refuse(
            dialect.name(),
            kernel,
            "64-bit index locals in a module with device calls are not lowered yet",
        ));
    }
    let order = reached(m, entry);
    if let Some(why) = array_argument_refusal(&order) {
        return Err(refuse(dialect.name(), kernel, why));
    }
    if dialect.typed_atomics() {
        // A typed atomic buffer is declared once, so an atomic anywhere in the module types it. A dialect that
        // passes buffers to its functions types those parameters too, and one with no spelling for that declines.
        let passes_buffers = dialect.buffer_argument("b0", false, sc.signed).is_some();
        let in_callee = order
            .iter()
            .any(|(i, _)| scope::uses_atomics(&m.fns[*i].body));
        let untyped = dialect.atomic_buffer_argument("b0", sc.signed).is_none()
            || dialect.atomic_array_argument("a0", sc.signed).is_none();
        if passes_buffers && untyped && (in_callee || scope::uses_atomics(&kernel.body)) {
            return Err(refuse(
                dialect.name(),
                kernel,
                "atomics in a module with device calls are not lowered yet",
            ));
        }
        for (i, bind) in &order {
            let mut places = BTreeSet::new();
            scope::atomic_places(&instance(&m.fns[*i], kernel, bind).body, &mut places);
            for (a, decl) in (0u32..).zip(&kernel.allocs) {
                if places.contains(&format!("a{a}")) {
                    if decl.space == MemorySpace::Private {
                        return Err(refuse(
                            dialect.name(),
                            kernel,
                            "an atomic on a Private array is not lowered",
                        ));
                    }
                    sc.atomic.insert(format!("a{a}"));
                }
            }
            for k in (0u32..).take(bind.len()) {
                if places.contains(&format!("b{k}")) {
                    sc.atomic.insert(bound(bind, k).name());
                }
            }
        }
        for decl in sc.buffers.iter_mut().chain(&mut sc.shared) {
            decl.atomic = sc.atomic.contains(&decl.name);
        }
    }
    let mut functions = String::new();
    for (i, bind) in &order {
        functions.push_str(&function(dialect, m, (*i, bind), kernel, &sc)?);
    }
    let mut body = String::new();
    stmt::emit_body(dialect, kernel, &sc, Some(&m.fns), (&[], &[]), &mut body)?;
    let mut out = dialect.prologue_for(&sc.layout(kernel), false);
    let Some(at) = out.find(dialect.entry_marker()) else {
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

/// What of the entry's a buffer parameter of a device function is bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Target {
    /// Buffer parameter `b{n}` of the entry.
    Buffer(u32),
    /// Shared or private array `a{n}` of the entry.
    Alloc(u32),
}

impl Target {
    /// The name the walker gives it.
    pub fn name(self) -> String {
        match self {
            Target::Buffer(b) => format!("b{b}"),
            Target::Alloc(a) => format!("a{a}"),
        }
    }
}

/// For each parameter of a function, what is bound to it (`None` for a scalar). The entry's own is empty: each of its
/// buffers is itself.
pub type Bind = Vec<Option<Target>>;

/// The functions `entry` reaches, each with its binding, callees before callers. `m` must pass `check_module`.
pub fn reached(m: &Module, entry: u32) -> Vec<(usize, Bind)> {
    let mut out = Vec::new();
    instances(m, entry as usize, &[], &mut BTreeSet::new(), &mut out);
    out
}

/// What buffer `b` of a function bound by `bind` is.
pub fn bound(bind: &[Option<Target>], b: u32) -> Target {
    bind.get(b as usize)
        .copied()
        .flatten()
        .unwrap_or(Target::Buffer(b))
}

/// `f` as the instance bound by `bind`: it sees the arrays of `entry`, and a place on a parameter bound to one of
/// them is that array's element.
pub fn instance(f: &KernelFn, entry: &KernelFn, bind: &[Option<Target>]) -> KernelFn {
    let mut out = f.clone();
    out.allocs.clone_from(&entry.allocs);
    retarget(&mut out.body, bind);
    out
}

fn retarget(block: &mut Block, bind: &[Option<Target>]) {
    for s in &mut block.0 {
        match s {
            Stmt::Load { place, .. }
            | Stmt::Store { place, .. }
            | Stmt::MaskedLoad { place, .. }
            | Stmt::MaskedStore { place, .. }
            | Stmt::AtomicRmw { place, .. }
            | Stmt::AtomicCas { place, .. }
            | Stmt::AtomicCasWeak { place, .. } => {
                let Place::Logical { buffer, coords } = place else {
                    continue;
                };
                if let (Target::Alloc(alloc), [index]) = (bound(bind, *buffer), coords.as_slice()) {
                    let index = index.clone();
                    *place = Place::Alloc { alloc, index };
                }
            }
            Stmt::If { then, els, .. } => {
                retarget(then, bind);
                retarget(els, bind);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => retarget(body, bind),
            _ => {}
        }
    }
}

/// What a call with `args`, made in a function bound by `bind`, binds in its callee.
pub fn bind_of(bind: &[Option<Target>], args: &[CallArg]) -> Bind {
    args.iter()
        .map(|a| match a {
            CallArg::Buffer(b) => Some(bound(bind, *b)),
            // Only the entry has arrays.
            CallArg::Alloc(a) => Some(Target::Alloc(*a)),
            _ => None,
        })
        .collect()
}

/// The named refusal of a module in which some call passes a shared or private array as an argument, if one does: only
/// buffers of the entry are passed to a device function. `order` is [`reached`].
pub fn array_argument_refusal(order: &[(usize, Bind)]) -> Option<&'static str> {
    order
        .iter()
        .any(|(_, bind)| bind.iter().flatten().any(|t| matches!(t, Target::Alloc(_))))
        .then_some("an array passed as an argument of a device call is not supported")
}

/// The distinct targets of `bind`, in order: what a dialect with buffer parameters declares and passes.
pub(crate) fn targets_of(bind: &[Option<Target>]) -> BTreeSet<Target> {
    bind.iter().flatten().copied().collect()
}

/// The name of function `i` on the buffers of `bind`.
pub fn name_of(i: usize, bind: &[Option<Target>]) -> String {
    bind.iter()
        .flatten()
        .fold(format!("fn{i}"), |s, t| match t {
            Target::Buffer(b) => format!("{s}_{b}"),
            Target::Alloc(a) => format!("{s}_a{a}"),
        })
}

/// Why `f` cannot be a callee in a module computing at `compute`, if it cannot: the v1 limits every emitter shares.
pub fn callee_refusal(f: &KernelFn, compute: ElementKind) -> Option<&'static str> {
    if f.compute != compute || f.locals.iter().any(|l| l.lanes != 1 || l.elem != compute) {
        return Some("a callee must have the entry's compute dtype in every local");
    }
    if !f.allocs.is_empty() {
        return Some("an allocation in a callee is not lowered yet");
    }
    if scope::uses_subgroup(&f.body) {
        return Some("a subgroup id in a callee is not lowered yet");
    }
    let flat = |p: &Param| match p.kind {
        // A struct's fields are scalar parameters of their own; the local check above holds them to `compute`.
        ParamKind::Scalar { .. } | ParamKind::Struct { .. } => true,
        ParamKind::Buffer { elem, rank, .. } => elem == compute && rank.is_none_or(|r| r == 1),
        _ => false,
    };
    if !f.params.iter().all(flat) {
        return Some(
            "a callee parameter that is not a scalar, a struct or a flat buffer of the compute dtype is not lowered yet",
        );
    }
    None
}

/// The locals a call of `f` passes by value, in order: each scalar parameter's, and each field's of a struct
/// parameter (a struct is flattened, as `unpopped`'s U23 allows).
pub fn value_params(f: &KernelFn) -> Vec<u32> {
    let mut out = Vec::new();
    for p in &f.params {
        match &p.kind {
            ParamKind::Scalar { local, .. } => out.push(*local),
            ParamKind::Struct { fields } => out.extend(fields.iter().map(|f| f.local)),
            _ => {}
        }
    }
    out
}

/// The expressions `args`, made in `caller`, pass by value, matching [`value_params`] of the callee. `None` for an
/// argument that is not lowered.
pub fn value_args(caller: &KernelFn, args: &[CallArg]) -> Option<Vec<ScalarExpr>> {
    let mut out = Vec::new();
    for a in args {
        match a {
            CallArg::Scalar(e) => out.push(e.clone()),
            CallArg::Struct(values) => out.extend(values.iter().cloned()),
            CallArg::Group(g) => {
                let group = caller.groups.get(*g as usize)?;
                out.extend(group.locals.iter().map(|&l| ScalarExpr::Local(l)));
            }
            CallArg::Buffer(_) | CallArg::Alloc(_) => {}
            _ => return None,
        }
    }
    Some(out)
}

/// Function `i` of `m` on the buffers of `bind` as a shader function.
fn function(
    d: &dyn Dialect,
    m: &Module,
    (i, bind): (usize, &[Option<Target>]),
    kernel: &KernelFn,
    entry: &Scope,
) -> Result<String, LowerError> {
    let f = &m.fns[i];
    let compute = kernel.compute;
    let no = |what: &str| refuse(d.name(), f, what);
    if let Some(why) = callee_refusal(f, compute) {
        return Err(no(why));
    }
    let params = value_params(f);
    let sc = Scope {
        signed: entry.signed,
        narrow: false,
        float: false,
        viewed: false,
        index64: false,
        other_sign: false,
        block: entry.block,
        grid: entry.grid,
        buffers: Vec::new(),
        shared: Vec::new(),
        subgroup: false,
        rte: std::cell::RefCell::default(),
        // The names here are the callee's own parameters, as its places say them.
        atomic: (0u32..)
            .take(bind.len())
            .filter(|&k| entry.atomic.contains(&bound(bind, k).name()))
            .map(|k| format!("b{k}"))
            .chain(entry.atomic.iter().filter(|n| n.starts_with('a')).cloned())
            .collect(),
        backend: entry.backend,
    };
    let name = name_of(i, bind);
    let values: Vec<u32> = f.all_results().collect();
    let buffers: Vec<String> = targets_of(bind)
        .into_iter()
        .filter_map(|t| {
            let atomic = entry.atomic.contains(&t.name());
            let b = match t {
                Target::Buffer(b) => b,
                Target::Alloc(a) => {
                    let private = kernel.allocs.get(a as usize)?.space == MemorySpace::Private;
                    return if atomic {
                        d.atomic_array_argument(&t.name(), entry.signed)
                    } else {
                        d.array_argument(&t.name(), private, entry.signed)
                    };
                }
            };
            let read_only = matches!(
                kernel.params.get(b as usize).map(|p| &p.kind),
                Some(ParamKind::Buffer {
                    role: BufferRole::Read,
                    ..
                })
            );
            if atomic {
                d.atomic_buffer_argument(&format!("b{b}"), entry.signed)
            } else {
                d.buffer_argument(&format!("b{b}"), read_only, entry.signed)
            }
        })
        .collect();
    let Some(mut out) = d.function(
        &name,
        params.len(),
        values.len(),
        f.locals.len(),
        sc.signed,
        &buffers,
    ) else {
        return Err(no("device calls are not lowered"));
    };
    for (a, local) in params.iter().enumerate() {
        out.push_str(&format!("    l{local} = x{a};\n"));
    }
    let body = instance(f, kernel, bind);
    stmt::emit_body(d, &body, &sc, Some(&m.fns), (&values, bind), &mut out)?;
    // The closing brace returns from a function with no value.
    if !values.is_empty() {
        for line in leave(d, &values) {
            out.push_str(&format!("    {line}\n"));
        }
    }
    out.push_str("}\n\n");
    Ok(out)
}

/// The statements that return from a function whose values are in the locals `values`.
pub(crate) fn leave(d: &dyn Dialect, values: &[u32]) -> Vec<String> {
    let Some((first, rest)) = values.split_first() else {
        return vec!["return;".to_string()];
    };
    (1..)
        .zip(rest)
        .map(|(i, &l)| d.out_store(i, l))
        .chain([format!("return l{first};")])
        .collect()
}

/// The functions `f` (bound by `bind`) reaches, each with its binding, callees before callers (`check_module`
/// refused any cycle).
fn instances(
    m: &Module,
    f: usize,
    bind: &[Option<Target>],
    seen: &mut BTreeSet<(usize, Bind)>,
    out: &mut Vec<(usize, Bind)>,
) {
    let mut calls = Vec::new();
    collect_calls(&m.fns[f].body, &mut calls);
    for (callee, args) in calls {
        let next = bind_of(bind, args);
        if seen.insert((callee, next.clone())) {
            instances(m, callee, &next, seen, out);
            out.push((callee, next));
        }
    }
}

fn collect_calls<'m>(b: &'m Block, out: &mut Vec<(usize, &'m [CallArg])>) {
    for s in &b.0 {
        match s {
            Stmt::Call { callee, args, .. } | Stmt::CallTuple { callee, args, .. } => {
                out.push((*callee as usize, args));
            }
            Stmt::If { then, els, .. } => {
                collect_calls(then, out);
                collect_calls(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_calls(body, out),
            _ => {}
        }
    }
}
