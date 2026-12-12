// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::BindlessLoad` and `Stmt::BindlessStore` as branches on the handle (ROADMAP row 9i).
//!
//! The table is a fixed list of the kernel's own buffer parameters, each already bound at its own binding, so the host
//! binds nothing extra and the device needs no descriptor-indexing feature. The handle is evaluated once, and the
//! branch for its index makes the ordinary access; `nonuniform` needs no spelling, because each lane branches for
//! itself. A handle that names no entry (a trap in the IR; these targets have none) stores nothing and loads zero.
//!
//! The result is checker-valid IR (the emitters check it again): a load declares its local outside the branches.

use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, KernelFn, LocalDecl, Place, Stmt};
use unpopped_vocab::ElementKind;

/// Replace every bindless access of `b`, adding the handle locals it needs to `kernel`; whether there was one.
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
        match st {
            Stmt::BindlessLoad {
                local,
                table,
                handle,
                coords,
                ..
            } => {
                changed = true;
                let elem = kernel.locals[local as usize].elem;
                out.push(Stmt::Let {
                    local,
                    init: zero(elem, kernel.compute),
                });
                // A load declares its local, so each branch loads into one of its own and assigns.
                let loaded = declare(kernel, elem);
                out.extend(select(kernel, &table, handle, |buffer| {
                    vec![
                        Stmt::Load {
                            local: loaded,
                            place: Place::Logical {
                                buffer,
                                coords: coords.clone(),
                            },
                        },
                        Stmt::Assign {
                            local,
                            value: ScalarExpr::Local(loaded),
                        },
                    ]
                }));
            }
            Stmt::BindlessStore {
                table,
                handle,
                coords,
                value,
                ..
            } => {
                changed = true;
                out.extend(select(kernel, &table, handle, |buffer| {
                    vec![Stmt::Store {
                        place: Place::Logical {
                            buffer,
                            coords: coords.clone(),
                        },
                        value: value.clone(),
                    }]
                }));
            }
            other => out.push(other),
        }
    }
    b.0 = out;
    changed
}

fn declare(kernel: &mut KernelFn, elem: ElementKind) -> u32 {
    let id = u32::try_from(kernel.locals.len()).expect("a local id fits u32");
    kernel.locals.push(LocalDecl::scalar(elem));
    id
}

/// Zero of type `elem`, spelled so that the checker accepts it in a kernel of `compute`.
fn zero(elem: ElementKind, compute: ElementKind) -> ScalarExpr {
    use ElementKind::{I8, I16, I32, I64, U8, U16, U32, U64};
    if matches!(elem, I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64) {
        ScalarExpr::ConstInt(0, elem)
    } else if elem == compute {
        ScalarExpr::Const(0.0)
    } else {
        ScalarExpr::Cast(
            Box::new(ScalarExpr::ConstInt(0, I32)),
            CastSpec {
                to: elem,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    }
}

/// Hold `handle` in a new local, then run `access(table[i])` in the branch where it equals `i`.
fn select(
    kernel: &mut KernelFn,
    table: &[u32],
    handle: ScalarExpr,
    access: impl Fn(u32) -> Vec<Stmt>,
) -> [Stmt; 2] {
    let held = declare(kernel, ElementKind::U32);
    let mut chain = Vec::new();
    for (index, &buffer) in table.iter().enumerate().rev() {
        chain = vec![Stmt::If {
            cond: ScalarExpr::Binary(
                BinaryOp::CmpEq,
                Box::new(ScalarExpr::Local(held)),
                Box::new(ScalarExpr::ConstInt(index as i128, ElementKind::U32)),
            ),
            then: Block(access(buffer)),
            els: Block(chain),
        }];
    }
    [
        Stmt::Let {
            local: held,
            init: handle,
        },
        chain.pop().expect("check_kernel refuses an empty table"),
    ]
}
