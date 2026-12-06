// SPDX-License-Identifier: MIT OR Apache-2.0
//! FP8 storage in `Backend::lower_kernel`: what the module declares, and what is declined by name.

use unpopped::backend::Backend;
use unpopped::ir::{RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{BufferRole, KernelFn, Param, Stmt};
use unpopped_vocab::ElementKind::{F32, F64, Fp8E4M3FN, Fp8E5M2, U8};

use crate::tests::assert_valid;
use crate::{SpirV, required_features};

use vulkane_test_support::fp8_kernel::convert;

fn nearest(from: unpopped_vocab::ElementKind, to: unpopped_vocab::ElementKind) -> KernelFn {
    convert(from, to, RoundMode::NearestEven, Saturation::Wrap)
}

#[test]
fn fp8_conversions_are_valid_modules_naming_eight_bit_storage() {
    for fmt in [Fp8E4M3FN, Fp8E5M2] {
        for k in [nearest(fmt, F32), nearest(F32, fmt)] {
            let g = SpirV.lower_kernel(&k).expect("lowers");
            assert_valid(&g);
            let need = required_features(g.words().expect("words")).expect("a module");
            assert!(need.shader_int8 && need.storage_buffer_8bit, "{need:?}");
            assert!(!need.shader_float16 && !need.shader_float64, "{need:?}");
            assert!(!need.rounding_mode_rte_f32, "{need:?}");
        }
    }
}

#[test]
fn u8_and_both_fp8_buffers_share_one_decorated_array() {
    let mut k = nearest(Fp8E4M3FN, F32);
    for (name, elem) in [("u", U8), ("e", Fp8E5M2)] {
        k.params
            .push(Param::buffer(name, elem, BufferRole::Read, Some(1)));
    }
    let g = SpirV.lower_kernel(&k).expect("lowers");
    assert_valid(&g);
}

/// `k` with the value its last statement stores replaced.
fn storing(mut k: KernelFn, value: E) -> KernelFn {
    let Some(Stmt::Store { value: v, .. }) = k.body.0.last_mut() else {
        panic!("the last statement stores");
    };
    *v = value;
    k
}

fn refused(k: &KernelFn, naming: &str) {
    let err = format!("{:?}", SpirV.lower_kernel(k).expect_err("declined"));
    assert!(err.contains(naming), "{naming}: {err}");
}

#[test]
fn what_fp8_does_not_lower_is_declined_by_name() {
    for round in [
        RoundMode::TowardZero,
        RoundMode::TowardPosInf,
        RoundMode::TowardNegInf,
    ] {
        refused(
            &convert(F32, Fp8E4M3FN, round, Saturation::Wrap),
            "only NearestEven",
        );
    }
    // One format to the other.
    refused(&nearest(Fp8E4M3FN, Fp8E5M2), "to and from F32 only");
    // Arithmetic on the stored codes.
    let sum = E::Add(Box::new(E::Local(0)), Box::new(E::Local(0)));
    refused(
        &storing(nearest(Fp8E4M3FN, Fp8E4M3FN), sum),
        "reached through a Cast",
    );
    // FP8 as the compute dtype, and in an `F64` kernel.
    let mut computing = nearest(F32, Fp8E4M3FN);
    computing.compute = Fp8E4M3FN;
    refused(&computing, "Fp8E4M3FN");
    let mut double = nearest(Fp8E4M3FN, F32);
    double.compute = F64;
    refused(&double, "Fp8E4M3FN");
}

/// Not only FP8: an operator over `F16` or `F64` values in an `F32` kernel was written as an invalid module.
#[test]
fn an_operator_over_another_float_type_is_declined() {
    use unpopped::ir::UnaryOp;
    use unpopped_vocab::ElementKind::F16;
    let x = || Box::new(E::Local(0));
    for ty in [F16, F64] {
        for value in [E::Add(x(), x()), E::Unary(UnaryOp::Neg, x())] {
            let mut k = storing(nearest(ty, ty), value);
            k.compute = F32;
            refused(&k, "reached through a Cast");
        }
    }
}
