// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` through GLSL: one `atomicCompSwap` per exchange, retried by the kernel, run on a device.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::cas_weak_kernel as cas;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use unpopped::kernel::MemoryOrder;
use vulkane_glsl_emit::Glsl;

#[test]
fn a_weak_exchange_stores_once_and_reports_it_on_a_device() {
    common::require_serialization_lock();
    let g = Glsl.lower_kernel(&cas::kernel()).expect("lowers");
    assert_eq!(
        g.source.matches("atomicCompSwap").count(),
        2,
        "{}",
        g.source
    );
    let Some(words) = glslang_words(&g) else {
        return; // skip already declared
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_cas_weak", None) else {
        return; // skip already declared
    };
    let got = gpu.run_grid("main", &words, cas::CELLS, [1, 1, 1]);
    cas::holds(&got).expect("cells");
}

#[test]
fn an_order_the_text_cannot_spell_is_declined_by_name() {
    let k = cas::kernel_with(MemoryOrder::Acquire, MemoryOrder::Relaxed);
    let err = Glsl.lower_kernel(&k).expect_err("declined");
    assert!(err.to_string().contains("Acquire"), "{err}");
}
