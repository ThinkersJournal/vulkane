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
use unpopped_vocab::ElementKind;
use unpopped_vocab::ElementKind::{F32, I32, U32};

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

/// [`raw_kernel`] with every access and both locals at `I32`, over the same `U32` storage: a type pun.
#[must_use]
pub fn punned() -> KernelFn {
    let mut k = raw_kernel();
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
    k
}

/// The input of [`punned`]: [`data`] with the top bit set, so a conversion in place of a bitcast would show.
#[must_use]
pub fn punned_data() -> Vec<u32> {
    data().iter().map(|w| w | 0x8000_0000).collect()
}

/// An `F32` kernel that copies `storage` buffers through `access` places (one of the two is `F32`, the other `U32`):
/// the bits must arrive unchanged. One thread and constant byte offsets: a float kernel lowers no index multiply.
#[must_use]
pub fn float_copy(storage: ElementKind, access: ElementKind) -> KernelFn {
    let at = |buffer, i: u32| Place::Raw {
        buffer,
        byte_offset: c(4 * i),
        elem: access,
    };
    let body = (0..THREADS)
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
            Param::buffer("data", storage, BufferRole::Read, Some(1)),
            Param::buffer("out", storage, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(access); THREADS as usize],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k
}

/// The input of [`float_copy`]: normal floats of both signs, so no NaN payload or denormal is at stake.
#[must_use]
pub fn float_data() -> Vec<u32> {
    (0..THREADS)
        .map(|i| (if i % 2 == 0 { 1.5f32 } else { -2.25 } * (i + 1) as f32).to_bits())
        .collect()
}
