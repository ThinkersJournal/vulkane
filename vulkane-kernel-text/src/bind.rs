// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a device call binds: each buffer parameter's target, the instance of a callee those targets make,
//! and the values a call passes and returns. A leaf, so that the statement walk and the module walk both
//! use it without referring to each other.

use std::collections::BTreeSet;

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, CallArg, KernelFn, ParamKind, Place, Stmt};

use crate::dialect::Dialect;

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
/// buffers of the entry are passed to a device function. `order` is [`crate::reached`].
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
