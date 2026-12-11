// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h through WGSL (compiled by naga): byte-addressed places, and a type pun between `I32` and `U32`
//! through them, run on a device.
//!
//! Without a device the live tests follow `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    AtomicOp, BufferRole, KernelFn, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind::U32;
use vulkane_wgsl_emit::Wgsl;

/// Lower `k`, then parse and validate it with naga; the source, the entry name and the SPIR-V words naga writes.
fn compiled(k: &KernelFn) -> (String, String, Vec<u32>) {
    check_kernel(k).unwrap_or_else(|e| panic!("the kernel must be checker-valid: {e:?}"));
    let g = Wgsl.lower_kernel(k).expect("WGSL lowers the raw places");
    let source = g.source;
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("naga validation: {e:?}\n{source}"));
    let words =
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .expect("naga writes SPIR-V");
    (source, g.name, words)
}

#[test]
fn a_byte_offset_is_spelled_as_a_shifted_element_index() {
    let (s, _, _) = compiled(&raw_kernel::raw_kernel());
    assert_eq!(s.matches(">> 2u)]").count(), 4, "{s}");
}

#[test]
fn a_punned_value_is_held_in_a_local_of_its_own_signedness() {
    let (s, _, _) = compiled(&raw_kernel::punned());
    assert!(s.contains("var l0: i32 = 0i;"), "{s}");
    assert!(s.contains("bitcast<i32>("), "{s}");
    assert!(s.contains("bitcast<u32>("), "{s}");
}

/// A buffer an atomic touches is `array<atomic<u32>>`, so a byte-addressed load of it must be an `atomicLoad` too:
/// naga rejects a plain read.
#[test]
fn a_raw_place_over_an_atomically_typed_buffer_is_accessed_atomically() {
    let mut k = raw_kernel::raw_kernel();
    k.params[1] = Param::buffer("out", U32, BufferRole::ReadWrite, Some(1));
    k.body.0.push(Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: Place::Logical {
            buffer: 1,
            coords: vec![E::ConstInt(0, U32)],
        },
        value: E::ConstInt(0, U32),
        order: MemoryOrder::Relaxed,
        scope: unpopped::exec::Scope::Device,
        old: None,
    });
    let (s, _, _) = compiled(&k);
    assert!(s.contains("atomicStore(&b1[(("), "{s}");
}

#[test]
fn raw_places_and_a_pun_give_the_right_words_on_a_device_through_wgsl() {
    common::require_serialization_lock();
    let plain = compiled(&raw_kernel::raw_kernel());
    let punned = compiled(&raw_kernel::punned());
    let Some(gpu) = gpu::Gpu::open("wgsl_kernel_raw") else {
        return; // skip already declared
    };
    for ((_, entry, words), data, high) in [
        (plain, raw_kernel::data(), 0),
        (punned, raw_kernel::punned_data(), 0x8000_0000),
    ] {
        let got = gpu.run(&entry, &words, &[&data]);
        for (t, &w) in got.iter().enumerate() {
            assert_eq!(w, raw_kernel::expected(t as u32) | high, "thread {t}");
        }
    }
}
