// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h: byte-addressed places. Thread `t` reads `data[(5t) % N]` through `Place::Raw`, parks it in a shared
//! array through `Place::AllocRaw`, and after a barrier stores its mirror thread's cell to `out[t]`:
//!
//! `out[t] = data[5 (N - 1 - t) % N]`.
//!
//! Every offset is a byte offset, so a lowering that takes it as an element index reads other cells.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::BinaryOp::BitAnd;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::U32;

/// Threads launched (one block) and the cells of each buffer.
pub const THREADS: u32 = 64;

fn c(v: u32) -> E {
    E::ConstInt(i128::from(v), U32)
}

fn bytes(index: E) -> E {
    E::Mul(Box::new(index), Box::new(c(4)))
}

/// The kernel. Buffers: `data`, `out`.
pub fn raw_kernel() -> KernelFn {
    let t = || E::Exec(ExecId::ThreadIdx(0));
    let from = E::Binary(
        BitAnd,
        Box::new(E::Mul(Box::new(t()), Box::new(c(5)))),
        Box::new(c(THREADS - 1)),
    );
    let mirror = E::Sub(Box::new(c(THREADS - 1)), Box::new(t()));
    let raw = |buffer, byte_offset| Place::Raw {
        buffer,
        byte_offset,
        elem: U32,
    };
    let tile = |byte_offset| Place::AllocRaw {
        alloc: 0,
        byte_offset,
        elem: U32,
    };
    let body = vec![
        Stmt::Load {
            local: 0,
            place: raw(0, bytes(from)),
        },
        Stmt::Store {
            place: tile(bytes(t())),
            value: E::Local(0),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        Stmt::Load {
            local: 1,
            place: tile(bytes(mirror)),
        },
        Stmt::Store {
            place: raw(1, bytes(t())),
            value: E::Local(1),
        },
    ];
    let mut k = KernelFn::new(
        "raw_places",
        U32,
        vec![
            Param::buffer("data", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 2],
        Block(body),
    );
    k.allocs = vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        U32,
        Extent::Static(THREADS),
    )];
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// The input buffer.
#[must_use]
pub fn data() -> Vec<u32> {
    (0..THREADS).map(|i| 1000 + 3 * i).collect()
}

/// What `out[t]` must be.
#[must_use]
pub fn expected(t: u32) -> u32 {
    data()[(5 * (THREADS - 1 - t) % THREADS) as usize]
}
