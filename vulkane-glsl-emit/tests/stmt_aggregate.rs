// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h: whole-aggregate statements lower as the scalar statements they stand for, and `Sleep` emits nothing.

use unpopped::backend::Backend;
use unpopped::kernel::check_kernel;
use vulkane_glsl_emit::Glsl;
use vulkane_test_support::stmt_kernel;

fn same_code(pairs: &[(&str, unpopped::kernel::KernelFn, unpopped::kernel::KernelFn)]) {
    for (label, plain, other) in pairs {
        for k in [plain, other] {
            check_kernel(k).unwrap_or_else(|e| panic!("{label}: checker-valid: {e:?}"));
        }
        let a = Glsl
            .lower_kernel(plain)
            .unwrap_or_else(|e| panic!("{label}: the plain kernel must lower: {e:?}"));
        let b = Glsl
            .lower_kernel(other)
            .unwrap_or_else(|e| panic!("{label}: the other kernel must lower: {e:?}"));
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{label}");
    }
}

#[test]
fn a_whole_aggregate_statement_lowers_as_its_scalar_statements() {
    let pairs = stmt_kernel::aggregate_pairs();
    same_code(&pairs);
    // The control: the two plain kernels differ, so equality above is not between constants.
    let one = Glsl.lower_kernel(&pairs[0].1).expect("lowers");
    let other = Glsl.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(format!("{one:?}"), format!("{other:?}"));
}

#[test]
fn a_sleep_emits_nothing() {
    same_code(&stmt_kernel::sleep_pairs());
}

#[test]
fn a_matvec_lowers_as_the_scalar_loop() {
    same_code(&stmt_kernel::matvec_pairs());
}
