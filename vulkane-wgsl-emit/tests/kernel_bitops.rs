// SPDX-License-Identifier: MIT OR Apache-2.0
//! `UnaryOp::{Popc, Brev}` through WGSL (compiled by naga) (ROADMAP 8v): each at `I32` and `U32`, run on a device over zero, all ones, the signed
//! extremes and every single bit. An operand that is not 32 bits wide is still declined by name.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::bitop_kernel;
use vulkane_test_support::common;
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{I32, U32};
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
fn popc_and_brev_give_the_right_words_on_a_device_through_wgsl() {
    common::require_serialization_lock();
    let modules: Vec<_> = bitop_kernel::LOWERED
        .into_iter()
        .flat_map(|(name, op)| [I32, U32].map(|t| (name, op, t)))
        .map(|(name, op, t)| {
            let g = Wgsl
                .lower_kernel(&bitop_kernel::kernel(op, t))
                .unwrap_or_else(|e| panic!("{name} at {t:?}: {e:?}"));
            let words = naga_words(&g.source);
            (name, op, t, g.name, words)
        })
        .collect();
    let Some(gpu) = gpu::Gpu::open("wgsl_kernel_bitops") else {
        return; // skip already declared
    };
    let data = bitop_kernel::data();
    for (name, op, t, entry, words) in modules {
        let got = gpu.run(&entry, &words, &[&data]);
        for (&x, &y) in data.iter().zip(&got) {
            assert_eq!(
                y,
                bitop_kernel::expected(op, x),
                "{name} at {t:?} of {x:#010x}"
            );
        }
    }
}

#[test]
fn a_16_bit_operand_is_declined() {
    for (name, op) in bitop_kernel::OPS {
        // A 16-bit value is held in a 32-bit word here, and the bit operations take a 32-bit one only.
        let got = Wgsl.lower_kernel(&bitop_kernel::narrow(op));
        let text = format!("{got:?}");
        assert!(
            got.is_err() && text.contains("every value is a 32-bit scalar"),
            "{name}: {text}"
        );
    }
}

#[test]
fn clz_is_declined_by_name() {
    for t in [I32, U32] {
        let got = Wgsl.lower_kernel(&bitop_kernel::kernel(unpopped::ir::UnaryOp::Clz, t));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains("Clz"), "{t:?}: {text}");
    }
}
