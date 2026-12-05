// SPDX-License-Identifier: MIT OR Apache-2.0
//! FP8 conversion kernels (ROADMAP 8e): `out[t] = Cast(in[t])` between an `F32` buffer and an `Fp8E4M3FN` or
//! `Fp8E5M2` one, and the inputs that reach every code and every rounding boundary. The expected bytes are
//! `unpopped`'s oracle's for the same kernel.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32};

/// Threads launched, and so elements converted per run.
pub const THREADS: usize = 256;

/// The kernel converting a `from` buffer into a `to` buffer.
pub fn convert(from: ElementKind, to: ElementKind, round: RoundMode, sat: Saturation) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    KernelFn::new(
        "fp8",
        F32,
        vec![
            Param::buffer("in", from, BufferRole::Read, Some(1)),
            Param::buffer("out", to, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(from)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Cast(
                    Box::new(ScalarExpr::Local(0)),
                    CastSpec { to, round, sat },
                ),
            },
        ]),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]))
}

fn width(t: ElementKind) -> usize {
    if t == F32 { 4 } else { 1 }
}

/// The oracle's output bytes for `kernel` over the [`THREADS`] elements in `input`.
pub fn oracle(kernel: &KernelFn, from: ElementKind, to: ElementKind, input: &[u8]) -> Vec<u8> {
    let buffer =
        |t, bytes| KernelArg::Buffer(TypedBuffer::new(t, vec![THREADS as i64], vec![1], bytes));
    let mut args = vec![
        buffer(from, input.to_vec()),
        buffer(to, vec![0; THREADS * width(to)]),
    ];
    run_launch(kernel, &mut args).expect("the oracle runs the conversion");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("the second argument is a buffer")
    };
    out.bytes.clone()
}

/// The `f32` inputs of an encode into `to`: every value the format holds, the midpoint of each pair of neighbours with
/// the `f32` on either side of it (and past the largest finite one, where overflow begins), the extremes of `f32`, and
/// a spread of bit patterns. Padded with zeros to a multiple of [`THREADS`].
pub fn encode_inputs(to: ElementKind) -> Vec<f32> {
    let codes: Vec<u8> = (0..=255u8).collect();
    let decode = convert(to, F32, RoundMode::NearestEven, Saturation::Wrap);
    let mut values: Vec<f32> = oracle(&decode, to, F32, &codes)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect();
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    finite.sort_by(f32::total_cmp);
    let (low, high) = (finite[0], finite[finite.len() - 1]);
    // One step past each end, where the next code of an unbounded format would be.
    let step = high - finite[finite.len() - 2];
    finite.insert(0, low - step);
    finite.push(high + step);
    for pair in finite.windows(2) {
        let mid = (pair[0] + pair[1]) / 2.0;
        let bits = mid.to_bits();
        values.extend([mid, f32::from_bits(bits.wrapping_add(1))]);
        values.push(f32::from_bits(bits.wrapping_sub(1)));
    }
    for v in [
        0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
        f32::INFINITY,
        f32::NAN,
        1.0e-30,
        1.0e30,
    ] {
        values.extend([v, -v]);
    }
    let mut x = 0x9e37_79b9u32;
    for _ in 0..1024 {
        x = x.wrapping_mul(0x0001_9660).wrapping_add(0x3c6e_f35f);
        values.push(f32::from_bits(x));
    }
    values.resize(values.len().div_ceil(THREADS) * THREADS, 0.0);
    values
}
