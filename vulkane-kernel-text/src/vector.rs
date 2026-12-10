// SPDX-License-Identifier: MIT OR Apache-2.0
//! Which kernels keep their packed values as native vectors; every other one is scalarized.

use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, KernelFn, ParamKind, Place, Stmt};
use unpopped::types::map_children;
use unpopped_vocab::ElementKind;

use crate::Dialect;

pub(crate) fn native(d: &dyn Dialect, kernel: &KernelFn) -> bool {
    d.native_vectors() && native_vector_kernel(kernel)
}

/// An `I32`/`U32`/`F16`/`F32`/`F64` kernel whose every local and buffer has the compute dtype, whose packed locals have
/// 2 or 4 lanes, and whose packed values are built and used only by `Pack`, `Add`, `Sub`, `Mul`, `Min`,
/// `Max` (a float `Min`/`Max` is a lane-wise NaN-propagating composition), `Fma` (spelled by SPIR-V, GLSL and float MSL; a
/// dialect without it declines by name) and `Extract`: an emitter with
/// native vector types can lower it without [`crate::scalarize`].
#[must_use]
pub fn native_vector_kernel(kernel: &KernelFn) -> bool {
    matches!(
        kernel.compute,
        ElementKind::I32
            | ElementKind::U32
            | ElementKind::F16
            | ElementKind::F32
            | ElementKind::F64
    ) && kernel.locals.iter().any(|l| l.lanes > 1)
        && kernel
            .locals
            .iter()
            .all(|l| l.elem == kernel.compute && matches!(l.lanes, 1 | 2 | 4))
        && kernel
            .params
            .iter()
            .all(|p| matches!(p.kind, ParamKind::Buffer { elem, .. } if elem == kernel.compute))
        && block(kernel, &kernel.body)
}

fn is_packed(kernel: &KernelFn, local: u32) -> bool {
    usize::try_from(local)
        .ok()
        .and_then(|i| kernel.locals.get(i))
        .is_some_and(|l| l.lanes > 1)
}

fn packed(kernel: &KernelFn, e: &E) -> bool {
    match e {
        E::Local(v) => is_packed(kernel, *v),
        E::Pack(xs) => xs.iter().all(|x| scalar(kernel, x)),
        E::Add(a, b) | E::Sub(a, b) | E::Mul(a, b) => packed(kernel, a) && packed(kernel, b),
        E::Binary(BinaryOp::Min | BinaryOp::Max, a, b) => packed(kernel, a) && packed(kernel, b),
        E::Fma(a, b, c) => [a, b, c].iter().all(|x| packed(kernel, x)),
        _ => false,
    }
}

fn scalar(kernel: &KernelFn, e: &E) -> bool {
    match e {
        E::Extract(x, _) => packed(kernel, x),
        E::Local(v) => !is_packed(kernel, *v),
        E::Pack(_) => false,
        other => map_children(other, &mut |c| {
            if scalar(kernel, c) {
                Ok(c.clone())
            } else {
                Err(())
            }
        })
        .is_ok(),
    }
}

fn place(kernel: &KernelFn, p: &Place) -> bool {
    match p {
        Place::Logical { coords, .. } => coords.iter().all(|c| scalar(kernel, c)),
        _ => false,
    }
}

fn block(kernel: &KernelFn, b: &Block) -> bool {
    b.0.iter().all(|s| match s {
        Stmt::Let { local, init: v } | Stmt::Assign { local, value: v } => {
            if is_packed(kernel, *local) {
                packed(kernel, v)
            } else {
                scalar(kernel, v)
            }
        }
        Stmt::Load { local, place: p } => !is_packed(kernel, *local) && place(kernel, p),
        Stmt::Store { place: p, value } => place(kernel, p) && scalar(kernel, value),
        Stmt::If { cond, then, els } => {
            scalar(kernel, cond) && block(kernel, then) && block(kernel, els)
        }
        Stmt::While { cond, body } => scalar(kernel, cond) && block(kernel, body),
        Stmt::For {
            start,
            end,
            step,
            body,
            ..
        } => [start, end, step].iter().all(|e| scalar(kernel, e)) && block(kernel, body),
        Stmt::Break | Stmt::Continue | Stmt::Return | Stmt::Barrier { .. } => true,
        _ => false,
    })
}
