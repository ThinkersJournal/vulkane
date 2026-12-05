// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Bf16` kernels in `Backend::lower_kernel`: what the module declares, and what is declined by name.

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind::{Bf16, F32};

use crate::tests::assert_valid;
use crate::{SpirV, required_features};

use vulkane_test_support::float_kernel::{Case, float_kernel};

#[test]
fn a_bf16_kernel_computes_in_f32_and_names_what_it_needs() {
    let g = SpirV
        .lower_kernel(&float_kernel(Bf16, Case::MulAdd))
        .expect("lowers");
    assert_valid(&g);
    let s = &g.source;
    assert!(!s.contains("OpTypeFloat 16"), "no bfloat16 type: {s}");
    assert!(s.contains("OpFMul") && s.contains("OpFAdd"), "{s}");
    let need = required_features(g.words().expect("words")).expect("a module");
    assert!(need.shader_int16 && need.storage_buffer_16bit, "{need:?}");
    assert!(
        need.denorm_preserve_f32 && need.rounding_mode_rte_f32,
        "{need:?}"
    );
    assert!(!need.shader_float16 && !need.shader_float64, "{need:?}");
}

#[test]
fn a_bf16_literal_must_be_exact() {
    let with = |v: f64| {
        let mut k = float_kernel(Bf16, Case::MulAdd);
        let Some(Stmt::Store { value, .. }) = k.body.0.last_mut() else {
            panic!("the last statement stores");
        };
        *value = E::Add(Box::new(E::Local(0)), Box::new(E::Const(v)));
        SpirV.lower_kernel(&k)
    };
    with(1.007_812_5).expect("eight significant bits");
    let err = with(1.003_906_25).expect_err("nine significant bits");
    assert!(format!("{err:?}").contains("not exactly a Bf16"), "{err:?}");
}

#[test]
fn a_bf16_buffer_in_an_f32_kernel_is_declined() {
    let mut k = float_kernel(F32, Case::MulAdd);
    // An extra, unused buffer: the IR checker accepts it, so the decline is this backend's own.
    k.params
        .push(float_kernel(Bf16, Case::MulAdd).params[0].clone());
    let err = SpirV
        .lower_kernel(&k)
        .expect_err("no conversion is lowered");
    assert!(format!("{err:?}").contains("Bf16"), "{err:?}");
}
