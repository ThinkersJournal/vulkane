// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h through GLSL: a type pun through `Place::Raw` and `Place::AllocRaw`, compiled by `glslangValidator`
//! and run on a device.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{KernelFn, LocalDecl, Stmt, check_kernel};
use unpopped_vocab::ElementKind::{F32, U32};
use vulkane_glsl_emit::Glsl;

/// Lower, compile, validate and run `k` on `data`; `None` when a tool or the device is absent.
fn run(label: &str, k: &KernelFn, data: &[u32]) -> Option<Vec<u32>> {
    check_kernel(k).unwrap_or_else(|e| panic!("{label}: the kernel must be checker-valid: {e:?}"));
    let g = Glsl.lower_kernel(k).expect("GLSL lowers a same-size pun");
    let words = glslang_words(&g)?;
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let gpu = gpu::Gpu::open_with(label, None)?;
    Some(gpu.run("main", &words, &[data]))
}

#[test]
fn a_punned_load_and_store_keep_the_bits_through_glsl() {
    common::require_serialization_lock();
    let data = raw_kernel::punned_data();
    let Some(got) = run("glsl_kernel_pun", &raw_kernel::punned(), &data) else {
        return; // skip already declared
    };
    for (t, &w) in got.iter().enumerate() {
        let want = raw_kernel::expected(t as u32) | 0x8000_0000;
        assert_eq!(w, want, "thread {t}");
    }
}

#[test]
fn float_storage_read_as_u32_and_u32_storage_read_as_float_keep_the_bits_through_glsl() {
    common::require_serialization_lock();
    let data = raw_kernel::float_data();
    for (storage, access) in [(F32, U32), (U32, F32)] {
        let k = raw_kernel::float_copy(storage, access);
        if let Some(got) = run("glsl_kernel_pun_float", &k, &data) {
            assert_eq!(got, data, "{storage:?} storage through {access:?}");
        }
    }
}

/// A comparison of the punned `I32` value in a `U32` kernel would be spelled with the kernel's signedness: it is
/// refused.
#[test]
fn a_comparison_of_the_punned_value_is_refused_by_glsl() {
    let mut k = raw_kernel::punned();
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
    let got = Glsl.lower_kernel(&k);
    let text = format!("{got:?}");
    assert!(
        got.is_err() && text.contains("an integer Cmp(CmpLt) at I32 is not lowered"),
        "{text}"
    );
}
