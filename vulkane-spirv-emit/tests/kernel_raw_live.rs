// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h on a live device: `Place::Raw` and `Place::AllocRaw`.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use unpopped::backend::Backend;
use vulkane_spirv_emit::SpirV;

#[test]
fn byte_addressed_loads_and_stores_reach_the_right_cells_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&raw_kernel::raw_kernel())
        .expect("the SPIR-V backend lowers the raw places");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_raw", None) else {
        return; // skip already declared
    };
    let data = raw_kernel::data();
    let got = gpu.run(&g.name, &words, &[&data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, raw_kernel::expected(t as u32), "thread {t}");
    }
}
