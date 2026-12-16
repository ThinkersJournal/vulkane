// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` through HLSL: one `InterlockedCompareExchange` per exchange, retried by the kernel.

use unpopped::backend::Backend;
use unpopped::kernel::MemoryOrder;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::cas_weak_kernel as cas;

#[test]
fn each_exchange_is_one_interlocked_call() {
    let k = Hlsl
        .lower_kernel(&cas::kernel_without_count())
        .expect("lowers");
    assert_eq!(
        k.source.matches("InterlockedCompareExchange").count(),
        2,
        "{}",
        k.source
    );
}

#[test]
fn an_order_the_text_cannot_spell_is_declined_by_name() {
    let k = cas::kernel_with(MemoryOrder::Release, MemoryOrder::Relaxed);
    let err = Hlsl.lower_kernel(&k).expect_err("declined");
    assert!(err.to_string().contains("Release"), "{err}");
}
