// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h through GLSL: the paged gather whose element index is formed in `U64`, compiled by
//! `glslangValidator` and run on a device with `shaderInt64`.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::paged_kernel;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use vulkane::safe::DeviceFeatures;
use vulkane_glsl_emit::Glsl;

#[test]
fn a_paged_gather_with_a_64_bit_index_reads_through_the_table_through_glsl() {
    common::require_serialization_lock();
    let g = Glsl
        .lower_kernel(&paged_kernel::paged_kernel())
        .expect("GLSL lowers the paged gather");
    assert!(g.source.contains("GL_ARB_gpu_shader_int64"), "{}", g.source);
    assert!(g.source.contains("uint64_t l3"), "{}", g.source);
    let Some(words) = glslang_words(&g) else {
        return; // skip already declared
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let features = DeviceFeatures::new().with_shader_int64();
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_paged", Some((&features, "shaderInt64")))
    else {
        return;
    };
    let (table, data) = (paged_kernel::table(), paged_kernel::data());
    let got = gpu.run("main", &words, &[&table, &data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, paged_kernel::expected(t as u32), "thread {t}");
    }
}

#[test]
fn a_32_bit_kernel_with_64_bit_conditions_and_counter_compiles_through_glsl() {
    let g = Glsl
        .lower_kernel(&paged_kernel::wide_conditions_kernel())
        .expect("GLSL lowers it");
    let Some(words) = glslang_words(&g) else {
        return; // skip already declared
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(
            ok,
            "spirv-val rejected the module:
{err}
{}",
            g.source
        );
    }
}
