// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h: a paged gather. Thread `t` reads its page's physical number from `table`, forms the element
//! index in `U64`, and copies `data[index]` to `out[t]`:
//!
//! `index = u64(table[t >> SHIFT]) * PAGE + u64(t & (PAGE - 1))`, `out[t] = data[index]`.
//!
//! The pages are stored in reverse order, so a gather that skips the table reads other cells. The index stays small
//! (the buffers are small): this proves the 64-bit index path lowers and runs, not an index beyond 2^32.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::BinaryOp::{BitAnd, Shr};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{U8, U32, U64};

/// Threads launched (one block) and the cells of each buffer.
pub const THREADS: u32 = 256;
/// log2 of the page size.
pub const SHIFT: u32 = 4;
/// Cells per page.
pub const PAGE: u32 = 1 << SHIFT;

fn c(v: u32) -> E {
    E::ConstInt(i128::from(v), U32)
}

fn wide(e: E) -> E {
    E::Cast(
        Box::new(e),
        CastSpec {
            to: U64,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn at(buffer: u32, local: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Local(local)],
    }
}

/// The kernel. Buffers: `table`, `data`, `out`.
pub fn paged_kernel() -> KernelFn {
    let bin = |op, a, b| E::Binary(op, Box::new(a), Box::new(b));
    let body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Let {
            local: 1,
            init: bin(Shr, E::Local(0), c(SHIFT)),
        },
        Stmt::Load {
            local: 2,
            place: at(0, 1),
        },
        Stmt::Let {
            local: 3,
            init: E::Add(
                Box::new(E::Mul(
                    Box::new(wide(E::Local(2))),
                    Box::new(E::ConstInt(i128::from(PAGE), U64)),
                )),
                Box::new(wide(bin(BitAnd, E::Local(0), c(PAGE - 1)))),
            ),
        },
        Stmt::Load {
            local: 4,
            place: at(1, 3),
        },
        Stmt::Store {
            place: at(2, 0),
            value: E::Local(4),
        },
    ];
    let mut locals = vec![LocalDecl::scalar(U32); 5];
    locals[3] = LocalDecl::scalar(U64);
    let mut k = KernelFn::new(
        "paged",
        U32,
        vec![
            Param::buffer("table", U32, BufferRole::Read, Some(1)),
            Param::buffer("data", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// The page table: logical page `p` lives at physical page `pages - 1 - p`.
pub fn table() -> Vec<u32> {
    let pages = THREADS / PAGE;
    (0..THREADS)
        .map(|p| (pages - 1).saturating_sub(p))
        .collect()
}

/// The paged data cells, each distinct.
pub fn data() -> Vec<u32> {
    (0..THREADS).map(|i| 1000 + 3 * i).collect()
}

/// What `out[t]` must hold.
pub fn expected(t: u32) -> u32 {
    let phys = THREADS / PAGE - 1 - t / PAGE;
    1000 + 3 * (phys * PAGE + t % PAGE)
}

/// A `U32` kernel whose `U64` values are a `For` counter, an `If` condition and a `Select` condition. It stores `1`
/// from the loop, then `2` (the `Select`'s taken arm) to `out[0]`.
pub fn wide_conditions_kernel() -> KernelFn {
    let long = |v: i128| E::ConstInt(v, U64);
    let store = |value| Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![c(0)],
        },
        value,
    };
    let body = vec![
        Stmt::For {
            local: 0,
            start: long(0),
            end: long(4),
            step: long(1),
            body: Block(vec![Stmt::If {
                cond: E::Local(0),
                then: Block(vec![store(c(1))]),
                els: Block(vec![]),
            }]),
            unroll: Default::default(),
        },
        Stmt::Let {
            local: 1,
            init: long(1),
        },
        store(E::Select(
            Box::new(E::Local(1)),
            Box::new(c(2)),
            Box::new(c(3)),
        )),
    ];
    let mut k = KernelFn::new(
        "wide_conditions",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U64); 2],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k
}

/// The first element [`far_gather_kernel`] reads.
pub const FAR: u32 = 1 << 31;

/// A gather past element `2^31`: `out[t] = u32(data[u64(base[0]) + u64(t)])`, `data` a `U8` buffer. `base` comes
/// from a buffer so no compiler folds the index. Buffers: `base`, `data`, `out`.
pub fn far_gather_kernel() -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Let {
            local: 1,
            init: c(0),
        },
        Stmt::Load {
            local: 2,
            place: at(0, 1),
        },
        Stmt::Let {
            local: 3,
            init: E::Add(Box::new(wide(E::Local(2))), Box::new(wide(E::Local(0)))),
        },
        Stmt::Load {
            local: 4,
            place: at(1, 3),
        },
        Stmt::Store {
            place: at(2, 0),
            value: E::Cast(
                Box::new(E::Local(4)),
                CastSpec {
                    to: U32,
                    round: RoundMode::NearestEven,
                    sat: Saturation::Wrap,
                },
            ),
        },
    ];
    let mut locals = vec![LocalDecl::scalar(U32); 5];
    locals[3] = LocalDecl::scalar(U64);
    locals[4] = LocalDecl::scalar(U8);
    let mut k = KernelFn::new(
        "far_gather",
        U32,
        vec![
            Param::buffer("base", U32, BufferRole::Read, Some(1)),
            Param::buffer("data", U8, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// The byte at `data[FAR + t]`. Nonzero and unlike [`near_byte`] for every `t`.
pub fn far_byte(t: u32) -> u8 {
    (t % 100) as u8 + 100
}

/// The byte at `data[t]`: what a gather that dropped the high part of the index would read.
pub fn near_byte(t: u32) -> u8 {
    (t % 100) as u8 + 1
}

/// The element index of [`far_store_kernel`] and [`far_load_kernel`]: above the 32-bit range, with `5` in its low word.
pub const FAR_INDEX: i128 = (1 << 32) + 5;

fn far_kernel(store: bool) -> KernelFn {
    let far = E::ConstInt(FAR_INDEX, U64);
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Let {
            local: 1,
            init: far,
        },
    ];
    if store {
        body.push(Stmt::Store {
            place: at(0, 1),
            value: E::ConstInt(777, U32),
        });
        body.push(Stmt::Load {
            local: 2,
            place: Place::Logical {
                buffer: 0,
                coords: vec![c(5)],
            },
        });
    } else {
        body.push(Stmt::Load {
            local: 2,
            place: at(0, 1),
        });
    }
    body.push(Stmt::Store {
        place: at(1, 0),
        value: E::Local(2),
    });
    let mut locals = vec![LocalDecl::scalar(U32); 3];
    locals[1] = LocalDecl::scalar(U64);
    let mut k = KernelFn::new(
        "far",
        U32,
        vec![
            Param::buffer("data", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// Every thread stores `777` through the index [`FAR_INDEX`], then reads `data[5]` into `out[t]`.
pub fn far_store_kernel() -> KernelFn {
    far_kernel(true)
}

/// Every thread reads `data[FAR_INDEX]` into `out[t]`.
pub fn far_load_kernel() -> KernelFn {
    far_kernel(false)
}
