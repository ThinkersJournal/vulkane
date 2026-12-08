// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h on a live device: a paged gather whose element index is formed in `U64`.
//!
//! Without a device or `shaderInt64` the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::paged_kernel;

use unpopped::backend::Backend;
use vulkane::safe::DeviceFeatures;
use vulkane_spirv_emit::SpirV;

#[test]
fn a_paged_gather_with_a_64_bit_index_reads_through_the_table_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&paged_kernel::paged_kernel())
        .expect("the SPIR-V backend lowers the paged gather");
    let words = g.words().expect("words").to_vec();
    assert!(
        vulkane_spirv_emit::required_features(&words)
            .expect("a module")
            .shader_int64
    );
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let features = DeviceFeatures::new().with_shader_int64();
    let Some(gpu) = gpu::Gpu::open_with("kernel_paged", Some((&features, "shaderInt64"))) else {
        return; // skip already declared
    };
    let (table, data) = (paged_kernel::table(), paged_kernel::data());
    let got = gpu.run(&g.name, &words, &[&table, &data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, paged_kernel::expected(t as u32), "thread {t}");
    }
}
