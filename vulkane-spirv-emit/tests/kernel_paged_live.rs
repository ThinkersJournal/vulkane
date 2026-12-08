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

#[test]
fn a_gather_past_element_2_to_the_31_reads_the_far_bytes_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&paged_kernel::far_gather_kernel())
        .expect("the SPIR-V backend lowers the far gather");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let features = DeviceFeatures::new()
        .with_shader_int64()
        .with_shader_int8()
        .with_storage_buffer8_bit_access();
    let Some(gpu) = gpu::Gpu::open_with("kernel_far", Some((&features, "shaderInt64 + int8")))
    else {
        return; // skip already declared
    };
    let Some(got) = gpu.run_far(
        &g.name,
        &words,
        paged_kernel::FAR,
        paged_kernel::THREADS,
        paged_kernel::near_byte,
        paged_kernel::far_byte,
    ) else {
        eprintln!(
            "kernel_far: skipped, {} cannot hold the buffer",
            gpu.identity()
        );
        return;
    };
    eprintln!("kernel_far: ran on {}", gpu.identity());
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, u32::from(paged_kernel::far_byte(t as u32)), "thread {t}");
    }
}
