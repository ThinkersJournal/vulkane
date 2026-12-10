// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h: a type pun through `Place::Raw` and `Place::AllocRaw`. Thread `t` reads the `U32` word `t` as an
//! `I32`, parks it in a `U32` shared array through an `I32` access, reads it back as an `I32`, and stores it to the
//! `U32` output through an `I32` access: the 32 bits must arrive unchanged.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use unpopped::backend::Backend;
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{KernelFn, LocalDecl, Stmt, check_kernel};
use unpopped_vocab::ElementKind::{F32, U32};
use vulkane_spirv_emit::SpirV;

/// `raw_kernel::punned`, checked.
fn punned() -> KernelFn {
    let k = raw_kernel::punned();
    check_kernel(&k).unwrap_or_else(|e| panic!("the punned kernel must be checker-valid: {e:?}"));
    k
}

#[test]
fn a_punned_load_and_store_keep_the_bits_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&punned())
        .expect("the SPIR-V backend lowers a same-size pun");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_pun", None) else {
        return; // skip already declared
    };
    let got = gpu.run(&g.name, &words, &[&raw_kernel::punned_data()]);
    for (t, &w) in got.iter().enumerate() {
        let want = raw_kernel::expected(t as u32) | 0x8000_0000;
        assert_eq!(w, want, "thread {t}");
    }
}

/// The emitter's comparisons take their signedness from the compute dtype, so a comparison of the punned `I32` value
/// in a `U32` kernel would be unsigned if it reached them: it is refused.
#[test]
fn a_comparison_of_the_punned_value_is_refused() {
    let mut k = punned();
    k.locals.push(LocalDecl::scalar(U32));
    let less = E::Binary(
        BinaryOp::CmpLt,
        Box::new(E::Local(0)),
        Box::new(E::Local(1)),
    );
    k.body.0.push(Stmt::Let {
        local: 2,
        init: less,
    });
    check_kernel(&k).unwrap_or_else(|e| panic!("the probe kernel must be checker-valid: {e:?}"));
    let got = SpirV.lower_kernel(&k);
    let text = format!("{got:?}");
    assert!(
        got.is_err() && text.contains("an integer Cmp(CmpLt) at I32 is not lowered"),
        "{text}"
    );
}

/// An `F32` kernel copies `F32` storage through `U32` accesses: a bitcast on the way in and on the way out.
#[test]
fn a_float_buffer_read_and_written_as_u32_keeps_the_bits_on_a_device() {
    common::require_serialization_lock();
    let k = raw_kernel::float_copy(F32, U32);
    check_kernel(&k).unwrap_or_else(|e| panic!("the kernel must be checker-valid: {e:?}"));
    let g = SpirV.lower_kernel(&k).expect("lowers");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_pun_float", None) else {
        return; // skip already declared
    };
    let data = raw_kernel::float_data();
    assert_eq!(gpu.run(&g.name, &words, &[&data]), data);
}
