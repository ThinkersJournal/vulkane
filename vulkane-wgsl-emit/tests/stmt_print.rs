// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h: this language has no device print, so `Stmt::Print` is declined by name.

use unpopped::backend::Backend;
use vulkane_test_support::print_kernel;
use vulkane_wgsl_emit::Wgsl;

#[test]
fn a_print_is_declined_by_name() {
    let e = Wgsl
        .lower_kernel(&print_kernel::int_kernel())
        .expect_err("declined");
    assert!(format!("{e:?}").contains("no device print"), "{e:?}");
}
