// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` as a test kernel: 64 threads, each reads `x = in[t]`, reorders the four values `x`, `x + 1`, `x + 2`,
//! `x + 3` by the constant lane list [`LANES`] (one statement, one lane repeated), and stores
//! `r0 + 100 * r1 + 10000 * r2 + 1000000 * r3`, so any other order gives other words.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::U32;

/// Threads launched.
pub const THREADS: u32 = 64;

/// For each result, the index of its source among `x + 0 ..= x + 3`.
pub const LANES: [u8; 4] = [3, 3, 0, 1];

fn c(n: u64) -> E {
    E::ConstInt(i128::from(n), U32)
}

/// The kernel (`U32`).
#[must_use]
pub fn kernel() -> KernelFn {
    let tid = || E::Exec(ExecId::ThreadIdx(0));
    let place = |buffer| Place::Logical {
        buffer,
        coords: vec![tid()],
    };
    let x = || E::Local(0);
    let add = |a: E, b: E| E::Add(Box::new(a), Box::new(b));
    let mul = |a: E, b: E| E::Mul(Box::new(a), Box::new(b));
    let r = |i: u32| E::Local(1 + i);
    let packed = add(
        add(r(0), mul(r(1), c(100))),
        add(mul(r(2), c(10_000)), mul(r(3), c(1_000_000))),
    );
    KernelFn::new(
        "lane_shuffle",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 5],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: place(0),
            },
            Stmt::LaneShuffle {
                values: (0..4).map(|n| add(x(), c(n))).collect(),
                lanes: LANES.to_vec(),
                results: vec![1, 2, 3, 4],
            },
            Stmt::Store {
                place: place(1),
                value: packed,
            },
        ]),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

/// One word per thread.
#[must_use]
pub fn data() -> Vec<u32> {
    (0..THREADS).collect()
}

/// What thread input `x` stores.
#[must_use]
pub fn expected(x: u32) -> u32 {
    let r = |i: usize| x + u32::from(LANES[i]);
    r(0) + 100 * r(1) + 10_000 * r(2) + 1_000_000 * r(3)
}
