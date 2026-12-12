// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9i on a live device: buffers selected by a handle (`Stmt::BindlessLoad`, `Stmt::BindlessStore`) through
//! the GLSL emitter. See `vulkane_test_support::bindless_kernel`: each thread's value tells which entry its load and
//! its store selected, and that a handle past the table stored nothing.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::bindless_kernel;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use vulkane_glsl_emit::Glsl;

#[test]
fn a_handle_selects_the_buffer_on_a_device() {
    common::require_serialization_lock();
    let Some(gpu) = gpu::Gpu::open("glsl_bindless") else {
        return; // skip already declared
    };
    let g = Glsl
        .lower_kernel(&bindless_kernel::bindless_kernel())
        .expect("the GLSL backend lowers the bindless kernel");
    let Some(words) = glslang::glslang_words(&g) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let got = gpu.run(
        "main",
        &words,
        &[&bindless_kernel::a(), &bindless_kernel::b()],
    );
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, bindless_kernel::expected(t as u32), "thread {t}");
    }
}
