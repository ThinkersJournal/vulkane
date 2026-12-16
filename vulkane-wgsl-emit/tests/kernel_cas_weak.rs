// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` through WGSL: one `atomicCompareExchangeWeak` per exchange, retried by the kernel, run on a device.

use vulkane_test_support::cas_weak_kernel as cas;
use vulkane_test_support::common;
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use unpopped::kernel::MemoryOrder;
use vulkane_wgsl_emit::Wgsl;

/// Parse and validate `source` with naga; the SPIR-V words naga writes for it.
fn naga_words(source: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("naga validation: {e:?}\n{source}"));
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .expect("naga writes SPIR-V")
}

#[test]
fn a_weak_exchange_stores_once_and_reports_it_on_a_device_through_wgsl() {
    common::require_serialization_lock();
    let g = Wgsl.lower_kernel(&cas::kernel()).expect("lowers");
    assert_eq!(
        g.source.matches("atomicCompareExchangeWeak").count(),
        2,
        "{}",
        g.source
    );
    let words = naga_words(&g.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_kernel_cas_weak") else {
        return; // skip already declared
    };
    let got = gpu.run_grid(&g.name, &words, cas::CELLS, [1, 1, 1]);
    cas::holds(&got).expect("cells");
}

#[test]
fn an_order_the_text_cannot_spell_is_declined_by_name() {
    let k = cas::kernel_with(MemoryOrder::AcqRel, MemoryOrder::Relaxed);
    let err = Wgsl.lower_kernel(&k).expect_err("declined");
    assert!(err.to_string().contains("AcqRel"), "{err}");
}
