// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` through SPIR-V: one `OpAtomicCompareExchange` per exchange, retried by the kernel, run on a
//! device. The order is an operand of that one instruction; a `SeqCst` order is declined by name.
//!
//! Without a device the live tests follow `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::cas_weak_kernel as cas;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use unpopped::kernel::MemoryOrder;
use vulkane_spirv_emit::SpirV;

fn run(order: MemoryOrder, failure: MemoryOrder, tag: &str) {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&cas::kernel_with(order, failure))
        .expect("lowers");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with(tag, None) else {
        return; // skip already declared
    };
    let got = gpu.run_grid(&g.name, &words, cas::CELLS, [1, 1, 1]);
    cas::holds(&got).expect("cells");
}

#[test]
fn a_relaxed_weak_exchange_stores_once_on_a_device() {
    run(
        MemoryOrder::Relaxed,
        MemoryOrder::Relaxed,
        "kernel_cas_weak_relaxed",
    );
}

#[test]
fn an_acquire_release_weak_exchange_stores_once_on_a_device() {
    run(
        MemoryOrder::AcqRel,
        MemoryOrder::Acquire,
        "kernel_cas_weak_acq_rel",
    );
}

#[test]
fn a_seq_cst_order_is_declined_by_name() {
    let k = cas::kernel_with(MemoryOrder::SeqCst, MemoryOrder::Relaxed);
    let err = SpirV.lower_kernel(&k).expect_err("declined");
    assert!(err.to_string().contains("SeqCst"), "{err}");
}
