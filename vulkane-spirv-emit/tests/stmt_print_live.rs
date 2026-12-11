// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h: `Stmt::Print` through the SPIR-V emitter, run on a device with the validation layer's debug printf
//! and compared with what unpopped's CPU oracle records.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other one.

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BufferRole, KernelFn, LocalDecl, Param, Place, PrintPart, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::{F64, U32};
use vulkane_spirv_emit::SpirV;
use vulkane_test_support::glslang;
use vulkane_test_support::print_kernel;

fn module(k: &KernelFn) -> (String, Vec<u32>, String) {
    let g = SpirV.lower_kernel(k).unwrap_or_else(|e| panic!("{e:?}"));
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    (g.name.clone(), words, print_kernel::expected_text(k))
}

#[test]
fn a_print_writes_what_the_oracle_records() {
    let modules = [
        module(&print_kernel::int_kernel()),
        module(&print_kernel::float_kernel()),
    ];
    // The control: the oracle recorded something, and not the same thing twice.
    assert!(modules[0].2.contains("i=-7 u=1\ninside\n"));
    assert_eq!(modules[1].2, "f=-2.5\n");
    print_kernel::run_and_compare(
        "a_print_writes_what_the_oracle_records",
        "kernel_print",
        &modules,
    );
}

#[test]
fn a_print_imports_the_instruction_set_once() {
    let g = SpirV
        .lower_kernel(&print_kernel::int_kernel())
        .expect("lowers");
    assert_eq!(g.source.matches("NonSemantic.DebugPrintf").count(), 1);
    assert_eq!(g.source.matches("OpExtInst ").count(), 2, "{}", g.source);
}

#[test]
fn a_print_of_an_f64_is_declined() {
    let mut k = print_kernel::float_kernel();
    k.params
        .push(Param::buffer("wide", F64, BufferRole::Read, Some(1)));
    k.locals.push(LocalDecl::scalar(F64));
    k.body.0.push(Stmt::Load {
        local: 1,
        place: Place::Logical {
            buffer: 2,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
    });
    k.body.0.push(Stmt::Print {
        parts: vec![PrintPart::Value(ScalarExpr::Local(1))],
    });
    check_kernel(&k).expect("checker-valid");
    let e = SpirV.lower_kernel(&k).expect_err("declined");
    assert!(format!("{e:?}").contains("`Print` of a F64"), "{e:?}");
}
