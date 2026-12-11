// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h through GLSL: `Stmt::Print` as `debugPrintfEXT`, compiled by `glslangValidator`, run on a device and
//! compared with what unpopped's CPU oracle records.

use unpopped::backend::Backend;
use unpopped::kernel::{PrintPart, Stmt};
use vulkane_glsl_emit::Glsl;
use vulkane_test_support::glslang::{glslang_words, validates};
use vulkane_test_support::print_kernel;

#[test]
fn a_print_writes_what_the_oracle_records_through_glsl() {
    let mut modules = Vec::new();
    for k in [print_kernel::int_kernel(), print_kernel::float_kernel()] {
        let g = Glsl.lower_kernel(&k).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(
            g.source.contains("#extension GL_EXT_debug_printf : enable"),
            "{}",
            g.source
        );
        let Some(words) = glslang_words(&g) else {
            return; // skip already declared
        };
        if let Some((ok, err)) = validates(&words) {
            assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
        }
        modules.push(("main".to_owned(), words, print_kernel::expected_text(&k)));
    }
    print_kernel::run_and_compare(
        "a_print_writes_what_the_oracle_records_through_glsl",
        "glsl_kernel_print",
        &modules,
    );
}

#[test]
fn a_print_text_that_a_literal_cannot_hold_is_declined() {
    let mut k = print_kernel::int_kernel();
    k.body.0.push(Stmt::Print {
        parts: vec![PrintPart::Text("a\tb".to_owned())],
    });
    let e = Glsl.lower_kernel(&k).expect_err("declined");
    assert!(format!("{e:?}").contains("printable ASCII"), "{e:?}");
}
