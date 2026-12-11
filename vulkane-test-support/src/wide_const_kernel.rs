// SPDX-License-Identifier: MIT OR Apache-2.0
//! One `Store` of one `ConstInt`, for the emitters' refusal of a constant outside the `i64` range
//! (`ConstInt` carries an `i128`).

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

/// `out[0] = v` at `ty`, checker-valid.
pub fn kernel(ty: ElementKind, v: i128) -> KernelFn {
    let mut k = KernelFn::new(
        "wide_const",
        ty,
        vec![Param::buffer("out", ty, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::ConstInt(0, ty)],
            },
            value: ScalarExpr::ConstInt(v, ty),
        }]),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    unpopped::kernel::check_kernel(&k).expect("a checker-valid probe");
    k
}
