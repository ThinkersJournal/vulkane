// SPDX-License-Identifier: MIT OR Apache-2.0
//! `UnaryOp::{Popc, Brev}` through GLSL (ROADMAP 8v): each at `I32` and `U32`, run on a device over zero, all ones, the signed
//! extremes and every single bit. An operand that is not 32 bits wide is still declined by name.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::bitop_kernel;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{I32, U32};
use vulkane_glsl_emit::Glsl;

#[test]
fn popc_and_brev_give_the_right_words_on_a_device_through_glsl() {
    common::require_serialization_lock();
    let mut modules = Vec::new();
    for (name, op) in bitop_kernel::LOWERED {
        for t in [I32, U32] {
            let g = Glsl
                .lower_kernel(&bitop_kernel::kernel(op, t))
                .unwrap_or_else(|e| panic!("{name} at {t:?}: {e:?}"));
            let Some(words) = glslang_words(&g) else {
                return; // skip already declared
            };
            if let Some((ok, err)) = validates(&words) {
                assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
            }
            modules.push((name, op, t, words));
        }
    }
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_bitops", None) else {
        return;
    };
    let data = bitop_kernel::data();
    for (name, op, t, words) in modules {
        let got = gpu.run("main", &words, &[&data]);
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
        let got = Glsl.lower_kernel(&bitop_kernel::narrow(op));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains(name), "{name}: {text}");
    }
}

#[test]
fn clz_is_declined_by_name() {
    for t in [I32, U32] {
        let got = Glsl.lower_kernel(&bitop_kernel::kernel(unpopped::ir::UnaryOp::Clz, t));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains("Clz"), "{t:?}: {text}");
    }
}
