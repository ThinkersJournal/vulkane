// SPDX-License-Identifier: MIT OR Apache-2.0
//! `UnaryOp::{Popc, Brev}` through SPIR-V (ROADMAP 8v): each at `I32` and `U32`, run on a device over zero, all ones, the signed
//! extremes and every single bit. An operand that is not 32 bits wide is still declined by name.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::bitop_kernel;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{I32, U32};
use vulkane_spirv_emit::SpirV;

#[test]
fn popc_and_brev_give_the_right_words_on_a_device() {
    common::require_serialization_lock();
    let modules: Vec<_> = bitop_kernel::LOWERED
        .into_iter()
        .flat_map(|(name, op)| [I32, U32].map(|t| (name, op, t)))
        .map(|(name, op, t)| {
            let g = SpirV
                .lower_kernel(&bitop_kernel::kernel(op, t))
                .unwrap_or_else(|e| panic!("{name} at {t:?}: {e:?}"));
            let words = g.words().expect("words").to_vec();
            if let Some((ok, err)) = glslang::validates(&words) {
                assert!(ok, "spirv-val rejected {name} at {t:?}:\n{err}");
            }
            (name, op, t, g.name, words)
        })
        .collect();
    let Some(gpu) = gpu::Gpu::open_with("kernel_bitops", None) else {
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
fn a_16_bit_operand_is_declined_by_name() {
    for (name, op) in bitop_kernel::OPS {
        let got = SpirV.lower_kernel(&bitop_kernel::narrow(op));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains(name), "{name}: {text}");
    }
}

#[test]
fn clz_is_declined_by_name() {
    for t in [I32, U32] {
        let got = SpirV.lower_kernel(&bitop_kernel::kernel(unpopped::ir::UnaryOp::Clz, t));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains("Clz"), "{t:?}: {text}");
    }
}
