// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` through SPIR-V: one thread reorders four values by a constant lane list, run on a device.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::lane_shuffle_kernel as shuffle;

use unpopped::backend::Backend;
use vulkane_spirv_emit::SpirV;

#[test]
fn a_lane_shuffle_gives_the_listed_order_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV.lower_kernel(&shuffle::kernel()).expect("lowers");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_lane_shuffle", None) else {
        return; // skip already declared
    };
    let data = shuffle::data();
    let got = gpu.run(&g.name, &words, &[&data]);
    for (&x, &y) in data.iter().zip(&got) {
        assert_eq!(y, shuffle::expected(x), "input {x}");
    }
}
