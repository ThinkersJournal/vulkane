// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::MatVec` as plain scalar statements (ROADMAP row 9h): one thread, one scalar multiply and add per term in `j`
//! order, the results held in a `Private` array and stored only after every operand has been read.

use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, LocalDecl, Place, Stmt, Unroll};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

/// Replace every `MatVec` of `b` this module can spell, adding the locals and arrays it needs to `kernel`; whether one
/// was. One it cannot spell is left in place, for the emitter to refuse by name.
pub(crate) fn expand_in(b: &mut Block, kernel: &mut KernelFn) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(b.0.len());
    for mut st in std::mem::take(&mut b.0) {
        match &mut st {
            Stmt::If { then, els, .. } => {
                changed |= expand_in(then, kernel);
                changed |= expand_in(els, kernel);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => {
                changed |= expand_in(body, kernel);
            }
            _ => {}
        }
        match expand(&st, kernel) {
            Some(scalar) => {
                changed = true;
                out.extend(scalar);
            }
            None => out.push(st),
        }
    }
    b.0 = out;
    changed
}

/// The index expression that names the first element of a run.
fn first_index(p: &Place) -> Option<&ScalarExpr> {
    match p {
        Place::Logical { coords, .. } if coords.len() == 1 => coords.first(),
        Place::Alloc { index, .. } => Some(index),
        _ => None,
    }
}

/// Element `offset` of the run that starts at `p`.
fn element(p: &Place, offset: ScalarExpr) -> Option<Place> {
    let at = ScalarExpr::Add(Box::new(first_index(p)?.clone()), Box::new(offset));
    match p {
        Place::Logical { buffer, .. } => Some(Place::Logical {
            buffer: *buffer,
            coords: vec![at],
        }),
        Place::Alloc { alloc, .. } => Some(Place::Alloc {
            alloc: *alloc,
            index: at,
        }),
        _ => None,
    }
}

/// The one 32-bit integer type every run's first index has, which the loop counters then take.
fn index_type(kernel: &KernelFn, runs: &[&Place]) -> Option<ElementKind> {
    let locals: Vec<Ty> = kernel.locals.iter().map(|l| l.ty()).collect();
    let mut found = None;
    for p in runs {
        let Ok(Ty::Scalar(t @ (ElementKind::I32 | ElementKind::U32))) =
            infer_ty_in(first_index(p)?, kernel.compute, &locals)
        else {
            return None;
        };
        if found.replace(t).is_some_and(|earlier| earlier != t) {
            return None;
        }
    }
    found
}

fn declare(kernel: &mut KernelFn, elem: ElementKind) -> u32 {
    let id = u32::try_from(kernel.locals.len()).expect("a local id fits u32");
    kernel.locals.push(LocalDecl::scalar(elem));
    id
}

fn counted(local: u32, ty: ElementKind, end: u32, body: Vec<Stmt>) -> Stmt {
    let int = |v: u32| ScalarExpr::ConstInt(i128::from(v), ty);
    Stmt::For {
        local,
        start: int(0),
        end: int(end),
        step: int(1),
        unroll: Unroll::None,
        body: Block(body),
    }
}

fn expand(st: &Stmt, kernel: &mut KernelFn) -> Option<Vec<Stmt>> {
    let Stmt::MatVec {
        out,
        matrix,
        input,
        bias,
        rows,
        cols,
    } = st
    else {
        return None;
    };
    // The emitters have the 32-bit index arithmetic the loop needs in a viewed kernel only.
    if kernel.compute != ElementKind::F32 || crate::view_interface(kernel).is_none() {
        return None;
    }
    let mut runs = vec![out, matrix, input];
    runs.extend(bias.as_ref());
    let ty = index_type(kernel, &runs)?;
    let (row, col) = (declare(kernel, ty), declare(kernel, ty));
    let back = declare(kernel, ty);
    let [sum, a, x, result] = [(); 4].map(|()| declare(kernel, ElementKind::F32));
    let held = u32::try_from(kernel.allocs.len()).expect("an allocation id fits u32");
    kernel.allocs.push(AllocDecl::new(
        format!("matvec{held}"),
        MemorySpace::Private,
        ElementKind::F32,
        Extent::Static(*rows),
    ));
    let local = ScalarExpr::Local;
    let at_row_start = ScalarExpr::Mul(
        Box::new(local(row)),
        Box::new(ScalarExpr::ConstInt(i128::from(*cols), ty)),
    );
    let term = ScalarExpr::Mul(Box::new(local(a)), Box::new(local(x)));
    let inner = vec![
        Stmt::Load {
            local: a,
            place: element(
                matrix,
                ScalarExpr::Add(Box::new(at_row_start), Box::new(local(col))),
            )?,
        },
        Stmt::Load {
            local: x,
            place: element(input, local(col))?,
        },
        Stmt::Assign {
            local: sum,
            value: ScalarExpr::Add(Box::new(local(sum)), Box::new(term)),
        },
    ];
    let start = match bias {
        Some(b) => Stmt::Load {
            local: sum,
            place: element(b, local(row))?,
        },
        None => Stmt::Let {
            local: sum,
            init: ScalarExpr::Const(0.0),
        },
    };
    let hold = Stmt::Store {
        place: Place::Alloc {
            alloc: held,
            index: local(row),
        },
        value: local(sum),
    };
    let write = vec![
        Stmt::Load {
            local: result,
            place: Place::Alloc {
                alloc: held,
                index: local(back),
            },
        },
        Stmt::Store {
            place: element(out, local(back))?,
            value: local(result),
        },
    ];
    Some(vec![
        counted(
            row,
            ty,
            *rows,
            vec![start, counted(col, ty, *cols, inner), hold],
        ),
        counted(back, ty, *rows, write),
    ])
}
