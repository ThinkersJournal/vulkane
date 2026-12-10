// SPDX-License-Identifier: MIT OR Apache-2.0
//! `UnaryOp::{Popc, Brev}` in MSL (ROADMAP 8v): the text at `I32` and `U32`. The words they give are checked on a Metal device by
//! `metal_device.rs`. An operand that is not 32 bits wide is still declined by name.

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{I32, U32};
use vulkane_msl_emit::Msl;
use vulkane_test_support::bitop_kernel;

#[test]
fn popc_and_brev_are_spelled_and_a_signed_operand_goes_through_uint() {
    for (name, op) in bitop_kernel::LOWERED {
        let f = match name {
            "Popc" => "popcount",
            _ => "reverse_bits",
        };
        for (t, want) in [
            (I32, format!("as_type<int>({f}(as_type<uint>(l0)))")),
            (U32, format!("{f}(l0)")),
        ] {
            let m = Msl
                .lower_kernel(&bitop_kernel::kernel(op, t))
                .unwrap_or_else(|e| panic!("{name} at {t:?}: {e:?}"));
            assert!(m.source.contains(&want), "{name} at {t:?}: {}", m.source);
            // The unsigned form is a substring of the signed one, so it also has to be free of the casts.
            if t == U32 {
                assert!(!m.source.contains("as_type<"), "{name}: {}", m.source);
            }
        }
    }
}

#[test]
fn a_16_bit_operand_is_declined_by_name() {
    for (name, op) in bitop_kernel::OPS {
        let got = Msl.lower_kernel(&bitop_kernel::narrow(op));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains(name), "{name}: {text}");
    }
}

#[test]
fn clz_is_declined_by_name() {
    for t in [I32, U32] {
        let got = Msl.lower_kernel(&bitop_kernel::kernel(unpopped::ir::UnaryOp::Clz, t));
        let text = format!("{got:?}");
        assert!(got.is_err() && text.contains("Clz"), "{t:?}: {text}");
    }
}
