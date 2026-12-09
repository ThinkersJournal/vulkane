// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Fma` through GLSL is `OpFmaKHR` in `F16`, `F32` and `F64` kernels, scalar and packed: the module glslang writes,
//! `spirv-val`, and on a live device one rounding, with inputs an unfused multiply-add gets wrong.

use vulkane_test_support::common;
use vulkane_test_support::glslang::{glslang_words, validates};
use vulkane_test_support::gpu;
use vulkane_test_support::vector_kernel::typed_fma_kernel;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{self, Bf16, F16, F32, F64};
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_glsl_emit::Glsl;

/// `OpFmaKHR`.
const OP_FMA_KHR: u32 = 4427;

fn count(words: &[u32], opcode: u32) -> usize {
    let (mut at, mut n) = (5, 0);
    while at < words.len() {
        n += usize::from(words[at] & 0xffff == opcode);
        at += (words[at] >> 16).max(1) as usize;
    }
    n
}

/// `(a, c, fused result)` words. With `a = 1 + 2^-k` and `c = -(1 + 2^(1-k))`, `a * a + c` is `2^-2k` rounded once
/// and `0` when the product is rounded first.
fn case(elem: ElementKind) -> ([u32; 2], [u32; 2], [u32; 2]) {
    let twice = |h: u32| [h | (h << 16); 2];
    let words = |v: f64| [v.to_bits() as u32, (v.to_bits() >> 32) as u32];
    match elem {
        F16 => (twice(0x3c10), twice(0xbc20), twice(3 << 10)),
        F32 => (
            [0x3f80_0800; 2],
            [0xbf80_1000; 2],
            [2f32.powi(-24).to_bits(); 2],
        ),
        _ => {
            let a = 1.0 + 2f64.powi(-27);
            let c = -(1.0 + 2f64.powi(-26));
            (words(a), words(c), words(a.mul_add(a, c)))
        }
    }
}

#[test]
fn fma_compiles_to_one_op_fma_khr() {
    for elem in [F16, F32, F64] {
        for lanes in [1u8, 2, 4] {
            let k = Glsl
                .lower_kernel(&typed_fma_kernel(elem, lanes, 0))
                .expect("lowers");
            let Some(words) = glslang_words(&k) else {
                return;
            };
            assert_eq!(count(&words, OP_FMA_KHR), 1, "{}", k.source);
            if let Some((ok, err)) = validates(&words) {
                assert!(ok, "spirv-val: {err}\n{}", k.source);
            }
        }
    }
}

#[test]
fn a_bf16_fma_is_a_typed_decline() {
    let refused = Glsl.lower_kernel(&typed_fma_kernel(Bf16, 1, 0));
    let text = format!("{:?}", refused.expect_err("declines"));
    assert!(text.contains("Fma"), "{text}");
}

fn device(elem: ElementKind) -> Option<gpu::Gpu> {
    let (features, name) = match elem {
        F16 => (
            DeviceFeatures::new()
                .with_shader_float16()
                .with_storage_buffer16_bit_access()
                .with_shader_fma_float16(),
            "shaderFloat16 + storageBuffer16BitAccess + shaderFmaFloat16",
        ),
        F32 => (
            DeviceFeatures::new().with_shader_fma_float32(),
            "shaderFmaFloat32",
        ),
        _ => (
            DeviceFeatures::new()
                .with_shader_float64()
                .with_shader_fma_float64(),
            "shaderFloat64 + shaderFmaFloat64",
        ),
    };
    gpu::Gpu::open_with_extensions(
        "glsl_fma",
        Some((&features, name)),
        Some(&DeviceExtensions::new().khr_shader_fma()),
    )
}

#[test]
fn fma_is_rounded_once_on_a_device_through_glsl() {
    common::require_serialization_lock();
    for elem in [F16, F32, F64] {
        let (a, c, want) = case(elem);
        let (a, c) = (a.repeat(256), c.repeat(256));
        // A width this device lacks is skipped alone: the others still run.
        if device(elem).is_none() {
            continue;
        }
        for lanes in [1u8, 2, 4] {
            for store in 0..if lanes == 1 { 1 } else { lanes } {
                let Some(gpu) = device(elem) else {
                    return;
                };
                let k = Glsl
                    .lower_kernel(&typed_fma_kernel(elem, lanes, store))
                    .expect("lowers");
                let Some(words) = glslang_words(&k) else {
                    return;
                };
                let got = gpu.run("main", &words, &[&a, &c]);
                assert_eq!(got[..2], want, "{elem:?} lanes {lanes} lane {store}");
            }
        }
    }
}
