// SPDX-License-Identifier: MIT OR Apache-2.0
//! 8- and 16-bit integer buffers (`I8`/`U8`/`I16`/`U16`) through WGSL (ROADMAP 8e). WGSL has no such types, so a buffer
//! is its bytes in `u32` words, little-endian: a load takes the element's bits out with `extractBits` (which extends
//! them by the signedness), a store clears and sets them with two atomics. The kernels are those of the SPIR-V and GLSL
//! arms; they are compiled by naga and run on a device, which needs no 8- or 16-bit feature.
//!
//! Without a device the live tests follow `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::gpu;
use vulkane_test_support::narrow_kernel;

use narrow_kernel::{THREADS, input_words, width};
use unpopped::backend::Backend;
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, KernelFn, Stmt};
use unpopped_vocab::ElementKind::{self, I8, I16, U8, U16};
use vulkane_wgsl_emit::Wgsl;

/// Lower `k`, then parse and validate it with naga: `(entry name, source, SPIR-V words)`.
fn compile(k: &KernelFn) -> (String, String, Vec<u32>) {
    let g = Wgsl.lower_kernel(k).expect("WGSL lowers the narrow kernel");
    let module = naga::front::wgsl::parse_str(&g.source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&g.source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("naga validation: {e:?}\n{}", g.source));
    let words =
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .expect("naga writes SPIR-V");
    (g.name, g.source, words)
}

fn on_device(elem: ElementKind, tag: &str) {
    common::require_serialization_lock();
    let (widen, _, widen_words) = compile(&narrow_kernel::widen_kernel(elem));
    let (wrap, _, wrap_words) = compile(&narrow_kernel::wrap_kernel(elem));
    let Some(gpu) = gpu::Gpu::open(tag) else {
        return; // skip already declared
    };
    let input = input_words(elem, 256);
    let got = gpu.run(&widen, &widen_words, &[&input]);
    for t in 0..THREADS {
        assert_eq!(
            got[t as usize],
            narrow_kernel::widened(elem, t),
            "{elem:?} t={t}"
        );
    }
    // Neighbouring elements of one word are stored by different invocations, so a lost store shows here.
    let got = gpu.run(&wrap, &wrap_words, &[&input]);
    let w = width(elem);
    let bytes: Vec<u8> = got.iter().flat_map(|x| x.to_le_bytes()).collect();
    for t in 0..THREADS as usize {
        let mut raw = [0u8; 4];
        raw[..w].copy_from_slice(&bytes[t * w..t * w + w]);
        assert_eq!(
            u32::from_le_bytes(raw),
            narrow_kernel::wrapped(elem, t as u32),
            "{elem:?} t={t}"
        );
    }
}

#[test]
fn i8_widens_with_sign_and_wraps_at_127_on_a_device_through_wgsl() {
    on_device(I8, "wgsl_narrow_i8");
}

#[test]
fn u8_widens_with_zeros_and_wraps_at_255_on_a_device_through_wgsl() {
    on_device(U8, "wgsl_narrow_u8");
}

#[test]
fn i16_widens_with_sign_and_wraps_at_32767_on_a_device_through_wgsl() {
    on_device(I16, "wgsl_narrow_i16");
}

#[test]
fn u16_widens_with_zeros_and_wraps_at_65535_on_a_device_through_wgsl() {
    on_device(U16, "wgsl_narrow_u16");
}

#[test]
fn a_narrow_buffer_is_u32_words_and_atomic_only_when_written() {
    for e in [I8, U8, I16, U16] {
        let (_, widen, _) = compile(&narrow_kernel::widen_kernel(e));
        assert!(
            widen.contains("var<storage, read> b0: array<u32>;"),
            "{e:?}: {widen}"
        );
        let (_, wrap, _) = compile(&narrow_kernel::wrap_kernel(e));
        assert!(
            wrap.contains("var<storage, read_write> b1: array<atomic<u32>>;"),
            "{e:?}: {wrap}"
        );
    }
}

/// An operator on the narrow value itself would run at 32 bits and not wrap, so it is declined: a binary one or a
/// `Select` by `unpopped`'s own lowering, which asks for an integer seam this walker does not give, and a condition
/// by the walker. Control: the same kernel as it stands lowers.
#[test]
fn an_operator_on_a_narrow_value_is_a_typed_decline() {
    for e in [I8, U8, I16, U16] {
        let with = |stmt: Stmt| {
            let mut k = narrow_kernel::widen_kernel(e);
            assert!(Wgsl.lower_kernel(&k).is_ok());
            let at = k
                .body
                .0
                .iter()
                .position(|s| matches!(s, Stmt::Store { .. }))
                .expect("the kernel stores");
            k.body.0.insert(at, stmt);
            format!("{:?}", Wgsl.lower_kernel(&k).expect_err("declined"))
        };
        let narrow = || Box::new(E::Local(1));
        let text = with(Stmt::Assign {
            local: 1,
            value: E::Binary(BinaryOp::BitXor, narrow(), narrow()),
        });
        assert!(text.contains("int_op"), "{e:?}: {text}");
        let text = with(Stmt::Assign {
            local: 1,
            value: E::Select(narrow(), narrow(), narrow()),
        });
        assert!(text.contains("int_op"), "{e:?}: {text}");
        let text = with(Stmt::If {
            cond: E::Local(1),
            then: Block(vec![]),
            els: Block(vec![]),
        });
        assert!(text.contains("condition is not lowered"), "{e:?}: {text}");
    }
}

/// Why the buffers are packed: naga rejects the type names. Control: the same module with `u32` parses.
#[test]
fn naga_has_no_8_or_16_bit_integer_type() {
    let src = |ty: &str| {
        format!(
            "@group(0) @binding(0) var<storage, read> a: array<{ty}>;\n@compute @workgroup_size(1)\nfn main() {{ let x = a[0]; }}\n"
        )
    };
    assert!(naga::front::wgsl::parse_str(&src("u32")).is_ok());
    for ty in ["i8", "u8", "i16", "u16"] {
        assert!(
            naga::front::wgsl::parse_str(&src(ty)).is_err(),
            "naga now accepts {ty}: the packed form could be replaced"
        );
    }
}
