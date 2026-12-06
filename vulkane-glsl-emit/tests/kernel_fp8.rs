// SPDX-License-Identifier: MIT OR Apache-2.0
//! FP8 conversions through GLSL (ROADMAP 8e): compiled by `glslangValidator` and run on a device against `unpopped`'s
//! oracle, bit for bit (`vulkane_test_support::fp8_kernel`; a `NaN` decodes to some `NaN` of the same sign). A device
//! without `shaderInt8` + `storageBuffer8BitAccess` prints a `SKIP (unsupported)` line. `VULKANE_DEVICE_NAME` selects
//! the adapter.

use vulkane_test_support::fp8_kernel::{THREADS, convert, encode_inputs, oracle};
use vulkane_test_support::glslang::{glslang_words, validates};
use vulkane_test_support::{common, gpu};

use unpopped::backend::Backend;
use unpopped::ir::{RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{KernelFn, Stmt};
use unpopped_vocab::ElementKind::{self, F32, Fp8E4M3FN, Fp8E5M2};
use vulkane::safe::DeviceFeatures;
use vulkane_glsl_emit::Glsl;

fn open(tag: &str) -> Option<gpu::Gpu> {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int8()
        .with_storage_buffer8_bit_access();
    gpu::Gpu::open_with(
        tag,
        Some((&features, "shaderInt8 + storageBuffer8BitAccess")),
    )
}

/// The device's output bytes for one batch, or `None` after a declared skip of the compiler.
fn run(gpu: &gpu::Gpu, kernel: &KernelFn, input: &[u8]) -> Option<Vec<u8>> {
    let g = Glsl
        .lower_kernel(kernel)
        .expect("GLSL lowers the FP8 kernel");
    let words = glslang_words(&g)?;
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let mut cells: Vec<u32> = input
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect();
    cells.resize(THREADS, 0);
    Some(
        gpu.run("main", &words, &[&cells])
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect(),
    )
}

#[test]
fn every_fp8_code_decodes_to_the_oracles_value_on_a_device_through_glsl() {
    let Some(gpu) = open("glsl_fp8_decode") else {
        return;
    };
    let codes: Vec<u8> = (0..=255u8).collect();
    for from in [Fp8E4M3FN, Fp8E5M2] {
        let k = convert(from, F32, RoundMode::NearestEven, Saturation::Wrap);
        let want = oracle(&k, from, F32, &codes);
        let Some(got) = run(&gpu, &k, &codes) else {
            return;
        };
        for (code, (g, w)) in got.chunks_exact(4).zip(want.chunks_exact(4)).enumerate() {
            let g = f32::from_le_bytes(g.try_into().expect("four bytes"));
            let w = f32::from_le_bytes(w.try_into().expect("four bytes"));
            let same = if w.is_nan() {
                g.is_nan() && g.is_sign_negative() == w.is_sign_negative()
            } else {
                g.to_bits() == w.to_bits()
            };
            assert!(
                same,
                "{from:?} code {code:#04x}: device {g:e}, oracle {w:e}"
            );
        }
    }
}

fn check_encode(gpu: &gpu::Gpu, to: ElementKind, sat: Saturation) {
    let k = convert(F32, to, RoundMode::NearestEven, sat);
    for batch in encode_inputs(to).chunks_exact(THREADS) {
        let input: Vec<u8> = batch.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want = oracle(&k, F32, to, &input);
        let Some(got) = run(gpu, &k, &input) else {
            return;
        };
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g,
                w,
                "{to:?} {sat:?} of {:#010x}: device {g:#04x}, oracle {w:#04x}",
                batch[i].to_bits()
            );
        }
    }
}

#[test]
fn f32_encodes_to_the_oracles_fp8_code_on_a_device_through_glsl() {
    let Some(gpu) = open("glsl_fp8_encode") else {
        return;
    };
    for to in [Fp8E4M3FN, Fp8E5M2] {
        for sat in [Saturation::Wrap, Saturation::ClampFinite] {
            check_encode(&gpu, to, sat);
        }
    }
}

#[test]
fn an_operator_or_a_condition_over_fp8_codes_is_declined() {
    let x = || Box::new(E::Local(0));
    let base = convert(
        Fp8E4M3FN,
        Fp8E4M3FN,
        RoundMode::NearestEven,
        Saturation::Wrap,
    );
    let mut sum = base.clone();
    let Some(Stmt::Store { value, .. }) = sum.body.0.last_mut() else {
        panic!("the last statement stores");
    };
    *value = E::Add(x(), x());
    let mut branch = base.clone();
    branch.body.0.push(Stmt::If {
        cond: E::Local(0),
        then: unpopped::kernel::Block(vec![]),
        els: unpopped::kernel::Block(vec![]),
    });
    for k in [sum, branch] {
        let err = format!("{:?}", Glsl.lower_kernel(&k).expect_err("declined"));
        assert!(err.contains("reached through a Cast"), "{err}");
    }
    // Control: the same buffers with a plain copy lower, and the codes are not converted.
    let mut copy = base;
    let Some(Stmt::Store { value, .. }) = copy.body.0.last_mut() else {
        panic!("the last statement stores");
    };
    *value = E::Local(0);
    let g = Glsl.lower_kernel(&copy).expect("a copy lowers");
    assert!(!g.source.contains('\u{1}'), "{}", g.source);
}
