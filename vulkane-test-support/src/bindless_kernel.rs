// SPDX-License-Identifier: MIT OR Apache-2.0
//! The row 9i test kernel: buffers selected by a handle (`Stmt::BindlessLoad`, `Stmt::BindlessStore`), one block of
//! `THREADS` threads over `a` (read and written), `b` (read) and `out`. Thread `t`:
//!
//! - `l1 = BindlessLoad([a, b][t & 1])`: even threads read `a`, odd threads `b`;
//! - `out[t] = UNTOUCHED`;
//! - `BindlessStore([a, out][(t >> 1) & 3], l1 + ADD)`: the store lands in `a`, in `out`, or (handles 2 and 3, past the table)
//!   nowhere;
//! - `out[t] = out[t] + a[t]`.
//!
//! Each of the six combinations of load entry and store entry gives a different value, so a lowering that picks the
//! wrong entry, or stores through a handle that names none, is told apart. The reference is [`expected`].

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::BinaryOp::{BitAnd, Shr};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::U32;

/// Threads launched (one block) and the cells of each buffer.
pub const THREADS: u32 = 256;
/// What `out[t]` holds where the selecting store did not write it.
pub const UNTOUCHED: u32 = 7;
/// What the selecting store adds to the value it loaded.
pub const ADD: u32 = 1_000_000;

fn c(v: u32) -> E {
    E::ConstInt(i128::from(v), U32)
}

fn binary(op: unpopped::ir::BinaryOp, a: E, b: E) -> E {
    E::Binary(op, Box::new(a), Box::new(b))
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Local(0)],
    }
}

/// The kernel. Buffers: `a`, `b`, `out`.
pub fn bindless_kernel() -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::BindlessLoad {
            local: 1,
            table: vec![0, 1],
            handle: binary(BitAnd, E::Local(0), c(1)),
            coords: vec![E::Local(0)],
            nonuniform: true,
        },
        Stmt::Store {
            place: at(2),
            value: c(UNTOUCHED),
        },
        Stmt::BindlessStore {
            table: vec![0, 2],
            handle: binary(BitAnd, binary(Shr, E::Local(0), c(1)), c(3)),
            coords: vec![E::Local(0)],
            value: E::Add(Box::new(E::Local(1)), Box::new(c(ADD))),
            nonuniform: true,
        },
        Stmt::Load {
            local: 2,
            place: at(2),
        },
        Stmt::Load {
            local: 3,
            place: at(0),
        },
        Stmt::Store {
            place: at(2),
            value: E::Add(Box::new(E::Local(2)), Box::new(E::Local(3))),
        },
    ];
    let mut k = KernelFn::new(
        "bindless",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U32); 4],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// The cells of `a` (`THREADS` of them).
pub fn a() -> Vec<u32> {
    (0..THREADS).map(|i| 1000 + 3 * i).collect()
}

/// The cells of `b`, none equal to one of `a`.
pub fn b() -> Vec<u32> {
    (0..THREADS).map(|i| 50_000 + 5 * i).collect()
}

/// What `out[t]` must hold.
pub fn expected(t: u32) -> u32 {
    let (a, b) = (1000 + 3 * t, 50_000 + 5 * t);
    let loaded = if t & 1 == 0 { a } else { b };
    match (t / 2) & 3 {
        0 => UNTOUCHED + loaded + ADD,
        1 => loaded + ADD + a,
        _ => UNTOUCHED + a,
    }
}
