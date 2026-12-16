// SPDX-License-Identifier: MIT OR Apache-2.0
//! A float atomic `Min` or `Max` is refused by name (ROADMAP row 8d): `unpopped` 0.139 admits one, and spelling it with
//! the integer atomics would compare the float's bits. `Add`, from the same fixture, is the control.

use unpopped::backend::Backend;
use unpopped::kernel::{AtomicOp, Stmt, check_kernel};
use unpopped_vocab::ElementKind::F32;
use vulkane_glsl_emit::Glsl;
use vulkane_test_support::atomic_float_kernel::atomic_float_kernel;

#[test]
fn a_float_atomic_min_or_max_is_declined_by_name() {
    assert!(
        Glsl.lower_kernel(&atomic_float_kernel(F32)).is_ok(),
        "Add lowers"
    );
    for swapped in [AtomicOp::Min, AtomicOp::Max] {
        let mut k = atomic_float_kernel(F32);
        let Some(Stmt::AtomicRmw { op, .. }) = k.body.0.first_mut() else {
            panic!("the fixture's first statement is the atomic add");
        };
        *op = swapped;
        assert_eq!(check_kernel(&k), Ok(()), "{swapped:?}");
        let err = Glsl.lower_kernel(&k).expect_err("declined");
        assert!(
            err.to_string().contains("float atomic"),
            "{swapped:?}: {err}"
        );
    }
}
