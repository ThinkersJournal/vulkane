// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h: a type pun through `Place::Raw` and `Place::AllocRaw`. Thread `t` reads the `U32` word `t` as an
//! `I32`, parks it in a `U32` shared array through an `I32` access, reads it back as an `I32`, and stores it to the
//! `U32` output through an `I32` access: the 32 bits must arrive unchanged.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::raw_kernel;

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped_vocab::ElementKind::{F32, I32, U32};
use vulkane_spirv_emit::SpirV;

/// `raw_kernel` with every access and both locals at `I32`, over the same `U32` storage.
fn punned() -> KernelFn {
    let mut k = raw_kernel::raw_kernel();
    k.locals = vec![LocalDecl::scalar(I32); 2];
    for s in &mut k.body.0 {
        let (Stmt::Load { place, .. } | Stmt::Store { place, .. }) = s else {
            continue;
        };
        match place {
            Place::Raw { elem, .. } | Place::AllocRaw { elem, .. } => *elem = I32,
            other => panic!("not a raw place: {other:?}"),
        }
    }
    check_kernel(&k).unwrap_or_else(|e| panic!("the punned kernel must be checker-valid: {e:?}"));
    k
}

#[test]
fn a_punned_load_and_store_keep_the_bits_on_a_device() {
    common::require_serialization_lock();
    let g = SpirV
        .lower_kernel(&punned())
        .expect("the SPIR-V backend lowers a same-size pun");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_pun", None) else {
        return; // skip already declared
    };
    // The top bit is set in every word, so a conversion in place of a bitcast would show.
    let data: Vec<u32> = raw_kernel::data().iter().map(|w| w | 0x8000_0000).collect();
    let got = gpu.run(&g.name, &words, &[&data]);
    for (t, &w) in got.iter().enumerate() {
        let want = raw_kernel::expected(t as u32) | 0x8000_0000;
        assert_eq!(w, want, "thread {t}");
    }
}

/// The emitter's comparisons take their signedness from the compute dtype, so a comparison of the punned `I32` value
/// in a `U32` kernel would be unsigned if it reached them: it is refused.
#[test]
fn a_comparison_of_the_punned_value_is_refused() {
    let mut k = punned();
    k.locals.push(LocalDecl::scalar(U32));
    let less = E::Binary(
        BinaryOp::CmpLt,
        Box::new(E::Local(0)),
        Box::new(E::Local(1)),
    );
    k.body.0.push(Stmt::Let {
        local: 2,
        init: less,
    });
    check_kernel(&k).unwrap_or_else(|e| panic!("the probe kernel must be checker-valid: {e:?}"));
    let got = SpirV.lower_kernel(&k);
    let text = format!("{got:?}");
    assert!(
        got.is_err() && text.contains("an integer Cmp(CmpLt) at I32 is not lowered"),
        "{text}"
    );
}

/// An `F32` kernel copies `F32` storage through `U32` accesses: a bitcast on the way in and on the way out.
#[test]
fn a_float_buffer_read_and_written_as_u32_keeps_the_bits_on_a_device() {
    common::require_serialization_lock();
    // One thread and constant byte offsets: a float kernel lowers no index multiply.
    let at = |buffer, i: u32| Place::Raw {
        buffer,
        byte_offset: E::ConstInt(i128::from(4 * i), U32),
        elem: U32,
    };
    let body = (0..raw_kernel::THREADS)
        .flat_map(|i| {
            [
                Stmt::Load {
                    local: i,
                    place: at(0, i),
                },
                Stmt::Store {
                    place: at(1, i),
                    value: E::Local(i),
                },
            ]
        })
        .collect();
    let mut k = KernelFn::new(
        "float_pun",
        F32,
        vec![
            Param::buffer("data", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); raw_kernel::THREADS as usize],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).unwrap_or_else(|e| panic!("the kernel must be checker-valid: {e:?}"));
    let g = SpirV.lower_kernel(&k).expect("lowers");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}");
    }
    let Some(gpu) = gpu::Gpu::open_with("kernel_pun_float", None) else {
        return; // skip already declared
    };
    // Normal floats of both signs, so no NaN payload or denormal is at stake.
    let data: Vec<u32> = (0..raw_kernel::THREADS)
        .map(|i| (if i % 2 == 0 { 1.5f32 } else { -2.25 } * (i + 1) as f32).to_bits())
        .collect();
    assert_eq!(gpu.run(&g.name, &words, &[&data]), data);
}
