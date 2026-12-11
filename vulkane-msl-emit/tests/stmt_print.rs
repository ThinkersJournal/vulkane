// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h: this language has no device print, so `Stmt::Print` is declined by name.

use unpopped::backend::Backend;
use vulkane_msl_emit::Msl;
use vulkane_test_support::print_kernel;

#[test]
fn a_print_is_declined_by_name() {
    let e = Msl
        .lower_kernel(&print_kernel::int_kernel())
        .expect_err("declined");
    assert!(format!("{e:?}").contains("no device print"), "{e:?}");
}
