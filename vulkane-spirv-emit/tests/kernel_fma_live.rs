// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Fma` (`OpFmaKHR`) in `F16`, `F32` and `F64` kernels, scalar and packed: the module's shape and required feature,
//! `spirv-val`, and on a live device one rounding, with inputs an unfused multiply-add gets wrong.

use vulkane_test_support::common;
use vulkane_test_support::glslang::validates;
use vulkane_test_support::gpu;
use vulkane_test_support::vector_kernel::typed_fma_kernel;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{self, F16, F32, F64};
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_spirv_emit::{SpirV, required_features};

/// `(a, c, fused result)` words, each filling one `u32` pair of the buffer. With `a = 1 + 2^-k` and
/// `c = -(1 + 2^(1-k))`, `a * a + c` is `2^-2k` rounded once and `0` when the product is rounded first.
fn case(elem: ElementKind) -> ([u32; 2], [u32; 2], [u32; 2]) {
    let twice = |h: u32| [h | (h << 16); 2];
    match elem {
        // k = 6
        F16 => (twice(0x3c10), twice(0xbc20), twice(3 << 10)),
        // k = 12
        F32 => (
            [0x3f80_0800; 2],
            [0xbf80_1000; 2],
            [2f32.powi(-24).to_bits(); 2],
        ),
        // k = 27
        _ => {
            let words = |v: f64| [v.to_bits() as u32, (v.to_bits() >> 32) as u32];
            let a = 1.0 + 2f64.powi(-27);
            let c = -(1.0 + 2f64.powi(-26));
            assert_ne!(
                a.mul_add(a, c),
                a * a + c,
                "the input tells fused from unfused"
            );
            (words(a), words(c), words(a.mul_add(a, c)))
        }
    }
}

#[test]
fn fma_is_one_op_fma_khr_and_asks_for_the_width_it_uses() {
    for elem in [F16, F32, F64] {
        for lanes in [1u8, 2, 4] {
            let g = SpirV
                .lower_kernel(&typed_fma_kernel(elem, lanes, 0))
                .expect("lowers");
            let text = &g.source;
            assert_eq!(text.matches("= OpFmaKHR").count(), 1, "{text}");
            assert!(text.contains("OpCapability FMAKHR"), "{text}");
            assert!(text.contains("SPV_KHR_fma"), "{text}");
            assert!(!text.contains("OpFMul"), "{text}");
            let words = g.words().expect("words");
            let need = required_features(words).expect("a module");
            assert_eq!(
                [
                    need.shader_fma_f16,
                    need.shader_fma_f32,
                    need.shader_fma_f64
                ],
                [elem == F16, elem == F32, elem == F64],
                "{elem:?} {lanes}"
            );
            if let Some((ok, err)) = validates(words) {
                assert!(ok, "spirv-val: {err}\n{text}");
            }
        }
    }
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
        "spirv_fma",
        Some((&features, name)),
        Some(&DeviceExtensions::new().khr_shader_fma()),
    )
}

#[test]
fn fma_is_rounded_once_on_a_device() {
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
                let g = SpirV
                    .lower_kernel(&typed_fma_kernel(elem, lanes, store))
                    .expect("lowers");
                let got = gpu.run(&g.name, g.words().expect("words"), &[&a, &c]);
                assert_eq!(got[..2], want, "{elem:?} lanes {lanes} lane {store}");
            }
        }
    }
}
