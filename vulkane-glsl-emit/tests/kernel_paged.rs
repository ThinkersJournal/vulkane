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

/// An index of 2^32 + 5 reaches no cell of a 256-cell buffer: not the cell `5` its low word names.
#[test]
fn an_index_above_the_32_bit_range_does_not_reach_a_low_cell_through_glsl() {
    common::require_serialization_lock();

    for (name, kernel, store) in [
        ("store", paged_kernel::far_store_kernel(), true),
        ("load", paged_kernel::far_load_kernel(), false),
    ] {
        let g = Glsl.lower_kernel(&kernel).expect("GLSL lowers it");
        let (source, words) = (g.source.clone(), glslang_words(&g));
        assert!(source.contains("2147483647"), "{source}");
        let Some(words) = words else {
            return; // skip already declared
        };
        let features = DeviceFeatures::new()
            .with_shader_int64()
            .with_robust_buffer_access();
        let Some(gpu) = gpu::Gpu::open_with(
            "glsl_kernel_far_index",
            Some((&features, "shaderInt64 + robustBufferAccess")),
        ) else {
            return;
        };
        eprintln!(
            "glsl far index {name}: {} (robustBufferAccess on)",
            gpu.identity()
        );
        let data = paged_kernel::data();
        let got = gpu.run("main", &words, &[&data]);
        let cell5 = data[5];
        if store {
            // The cell `5` keeps its value.
            assert!(got.iter().all(|&w| w == cell5), "store: {got:?}");
        } else {
            // The read does not come from the cell `5`.
            assert!(got.iter().all(|&w| w != cell5), "load: {got:?}");
        }
    }
}
