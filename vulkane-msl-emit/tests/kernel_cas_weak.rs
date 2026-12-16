// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` through MSL: one `atomic_compare_exchange_weak_explicit` per exchange, retried by the kernel.

use unpopped::backend::Backend;
use unpopped::kernel::MemoryOrder;
use vulkane_msl_emit::Msl;
use vulkane_test_support::cas_weak_kernel as cas;

#[test]
fn each_exchange_is_one_native_weak_call() {
    let m = Msl.lower_kernel(&cas::kernel()).expect("lowers");
    assert_eq!(
        m.source
            .matches("atomic_compare_exchange_weak_explicit")
            .count(),
        2,
        "{}",
        m.source
    );
    assert!(
        !m.source.contains("cas_e == cas_x"),
        "no spin loop: {}",
        m.source
    );
}

#[test]
fn an_order_metal_cannot_spell_is_declined_by_name() {
    let k = cas::kernel_with(MemoryOrder::AcqRel, MemoryOrder::Acquire);
    let err = Msl.lower_kernel(&k).expect_err("declined");
    assert!(err.to_string().contains("AcqRel"), "{err}");
}
