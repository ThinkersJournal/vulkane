// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` through GLSL: one thread reorders four values by a constant lane list, run on a device.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::lane_shuffle_kernel as shuffle;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use vulkane_glsl_emit::Glsl;

#[test]
fn a_lane_shuffle_gives_the_listed_order_on_a_device() {
    common::require_serialization_lock();
    let g = Glsl.lower_kernel(&shuffle::kernel()).expect("lowers");
    let Some(words) = glslang_words(&g) else {
        return; // skip already declared
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_lane_shuffle", None) else {
        return; // skip already declared
    };
    let data = shuffle::data();
    let got = gpu.run("main", &words, &[&data]);
    for (&x, &y) in data.iter().zip(&got) {
        assert_eq!(y, shuffle::expected(x), "input {x}");
    }
}
