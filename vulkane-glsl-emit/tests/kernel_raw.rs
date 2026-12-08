// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h through GLSL: `Place::Raw` and `Place::AllocRaw`, compiled by `glslangValidator` and run on a device.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use vulkane_glsl_emit::Glsl;

#[test]
fn byte_addressed_loads_and_stores_reach_the_right_cells_through_glsl() {
    common::require_serialization_lock();
    let g = Glsl
        .lower_kernel(&raw_kernel::raw_kernel())
        .expect("GLSL lowers the raw places");
    let Some(words) = glslang_words(&g) else {
        return; // skip already declared
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_raw", None) else {
        return;
    };
    let data = raw_kernel::data();
    let got = gpu.run("main", &words, &[&data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, raw_kernel::expected(t as u32), "thread {t}");
    }
}
