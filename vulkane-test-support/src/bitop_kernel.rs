// SPDX-License-Identifier: MIT OR Apache-2.0
//! The unpopped 0.61 integer bit operations (`UnaryOp::Popc`, `Clz`, `Brev`) as a test kernel: 64 threads, `out[t] = op(in[t])` over an
//! `I32` or `U32` kernel. SPIR-V, GLSL, WGSL and MSL lower `Popc` and `Brev` and run them on a device, and decline `Clz` by name;
//! HLSL declines all three. The facts are in `docs/design/unaryop-bitops-0.61.md`.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

/// Threads launched.
pub const THREADS: u32 = 64;

/// The three operations by name.
pub const OPS: [(&str, UnaryOp); 3] = [
    ("Popc", UnaryOp::Popc),
    ("Clz", UnaryOp::Clz),
    ("Brev", UnaryOp::Brev),
];

/// The operations SPIR-V, GLSL, WGSL and MSL lower.
pub const LOWERED: [(&str, UnaryOp); 2] = [("Popc", UnaryOp::Popc), ("Brev", UnaryOp::Brev)];

/// `out[t] = op(in[t])` at integer type `t` (`I32` or `U32`).
#[must_use]
pub fn kernel(op: UnaryOp, t: ElementKind) -> KernelFn {
    let tid = || E::Exec(ExecId::ThreadIdx(0));
    let place = |buffer| Place::Logical {
        buffer,
        coords: vec![tid()],
    };
    KernelFn::new(
        "bitop",
        t,
        vec![
            Param::buffer("a", t, BufferRole::Read, Some(1)),
            Param::buffer("out", t, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(t)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: place(0),
            },
            Stmt::Store {
                place: place(1),
                value: E::Unary(op, Box::new(E::Local(0))),
            },
        ]),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

/// One word per thread: zero, all ones, the signed extremes, every single bit, then scattered patterns.
#[must_use]
pub fn data() -> Vec<u32> {
    let edges = [0, u32::MAX, 0x7FFF_FFFF, 0x8000_0001];
    let bits = (0..32).map(|b| 1u32 << b);
    let rest = (1u32..).map(|i| i.wrapping_mul(0x9E37_79B9) >> (i % 17));
    edges
        .into_iter()
        .chain(bits)
        .chain(rest)
        .take(THREADS as usize)
        .collect()
}

/// What a lowered `op` gives for the 32-bit pattern `x`, at `I32` or `U32` alike.
#[must_use]
pub fn expected(op: UnaryOp, x: u32) -> u32 {
    match op {
        UnaryOp::Popc => x.count_ones(),
        UnaryOp::Brev => x.reverse_bits(),
        other => panic!("not a lowered bit operation: {other:?}"),
    }
}

/// `out[t] = (I32) op(in[t])` where `in` is `I16`: an operand that is not 32 bits wide, which no emitter lowers.
#[must_use]
pub fn narrow(op: UnaryOp) -> KernelFn {
    let mut k = kernel(op, ElementKind::I32);
    k.params[0] = Param::buffer("a", ElementKind::I16, BufferRole::Read, Some(1));
    k.locals = vec![LocalDecl::scalar(ElementKind::I16)];
    let Stmt::Store { value, .. } = &mut k.body.0[1] else {
        unreachable!("the second statement stores");
    };
    *value = E::Cast(
        Box::new(value.clone()),
        CastSpec {
            to: ElementKind::I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_are_checker_valid_at_both_integer_types_and_a_float_one_is_refused() {
        for (name, op) in OPS {
            unpopped::kernel::check_kernel(&narrow(op))
                .unwrap_or_else(|e| panic!("{name} of an I16: {e:?}"));
            for t in [ElementKind::I32, ElementKind::U32] {
                unpopped::kernel::check_kernel(&kernel(op, t))
                    .unwrap_or_else(|e| panic!("{name} at {t:?}: {e:?}"));
            }
            // The control: the checker refuses the same op on a float, so the emitters' own declines are what the tests below read.
            let float = unpopped::kernel::check_kernel(&kernel(op, ElementKind::F32));
            assert!(
                format!("{float:?}").contains("IntegerOnlyOperand"),
                "{name}: {float:?}"
            );
        }
    }
}
