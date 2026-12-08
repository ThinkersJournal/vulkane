// SPDX-License-Identifier: MIT OR Apache-2.0
//! A packed `Fma` (`OpFmaKHR`) in an `F32` kernel: the module's shape and required feature, `spirv-val`, and every
//! lane on a live device against `f32::mul_add`, with inputs an unfused multiply-add gets wrong.

use vulkane_test_support::common;
use vulkane_test_support::glslang::validates;
use vulkane_test_support::gpu;
use vulkane_test_support::vector_kernel::fma_kernel;

use unpopped::backend::Backend;
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_spirv_emit::{SpirV, required_features};

#[test]
fn a_packed_fma_is_one_vector_op_fma_khr_and_asks_for_the_feature() {
    for lanes in [2u8, 4] {
        let g = SpirV.lower_kernel(&fma_kernel(lanes, 0)).expect("lowers");
        let text = &g.source;
        assert_eq!(text.matches("= OpFmaKHR").count(), 1, "{text}");
        assert!(text.contains("OpCapability FMAKHR"), "{text}");
        assert!(text.contains("SPV_KHR_fma"), "{text}");
        assert!(!text.contains("OpFMul"), "{text}");
        let words = g.words().expect("words");
        let need = required_features(words).expect("a module");
        assert!(need.shader_fma_f32, "{need:?}");
        assert!(!need.shader_fma_f16 && !need.shader_fma_f64, "{need:?}");
        if let Some((ok, err)) = validates(words) {
            assert!(ok, "spirv-val: {err}\n{text}");
        }
    }
}

#[test]
fn every_lane_of_a_packed_fma_is_rounded_once_on_a_device() {
    common::require_serialization_lock();
    // (1 + 2^-12)^2 - (1 + 2^-11) is 2^-24 fused, and 0 when the product is rounded first.
    let a = f32::from_bits(0x3f80_0800);
    let c = -f32::from_bits(0x3f80_1000);
    let want = a.mul_add(a, c);
    assert_ne!(want, a * a + c, "the input tells fused from unfused");
    for lanes in [2u8, 4] {
        for store in 0..lanes {
            let features = DeviceFeatures::new().with_shader_fma_float32();
            let Some(gpu) = gpu::Gpu::open_with_extensions(
                "spirv_fma",
                Some((&features, "shaderFmaFloat32")),
                Some(&DeviceExtensions::new().khr_shader_fma()),
            ) else {
                return;
            };
            let g = SpirV
                .lower_kernel(&fma_kernel(lanes, store))
                .expect("lowers");
            let cells = 64;
            let got = gpu.run(
                &g.name,
                g.words().expect("words"),
                &[&vec![a.to_bits(); cells], &vec![c.to_bits(); cells]],
            );
            assert_eq!(got[0], want.to_bits(), "vec{lanes} lane {store}");
        }
    }
}
