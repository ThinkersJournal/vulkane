// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::AtomicCasWeak` as a test kernel over one `ReadWrite` buffer of [`CELLS`] cells pre-filled with the harness
//! sentinel. 64 threads of one workgroup each retry the weak exchange until it stores or finds another value, so a
//! spurious failure cannot change the result:
//!
//! - cell `t`: thread `t` exchanges the sentinel for `t + 1`, so every cell `t < 64` ends at `t + 1`;
//! - cell 64: every thread tries to exchange the sentinel for `t + 1`; exactly one stores, so it ends in `1 ..= 64`;
//! - cell 65: the thread that stored (the `Bool` local, read as an `If` condition) adds 1, so it ends at `sentinel + 1`.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::BinaryOp::CmpNe;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt,
};
use unpopped_vocab::ElementKind::{Bool, U32};

/// Threads launched (one workgroup).
pub const THREADS: u32 = 64;
/// Cells in the buffer.
pub const CELLS: usize = 66;
/// The value the harness fill leaves in a cell no thread wrote.
pub const SENTINEL: u32 = 0xAAAA_AAAA;

fn c(n: u64) -> E {
    E::ConstInt(i128::from(n), U32)
}

fn cell(index: E) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![index],
    }
}

/// One retry loop exchanging the sentinel of `place` for `desired` with the given orders. With `count`, the thread
/// that stores also adds 1 to cell 65, reading the `Bool` local as an `If` condition.
fn retry(place: Place, desired: E, order: MemoryOrder, failure: MemoryOrder, count: bool) -> Stmt {
    let won = if count {
        vec![
            Stmt::AtomicRmw {
                op: AtomicOp::Add,
                place: cell(c(65)),
                value: c(1),
                old: None,
                order: MemoryOrder::Relaxed,
                scope: Scope::Device,
            },
            Stmt::Break,
        ]
    } else {
        vec![Stmt::Break]
    };
    Stmt::While {
        cond: c(1),
        body: Block(vec![
            Stmt::AtomicCasWeak {
                place,
                expected: c(u64::from(SENTINEL)),
                desired,
                old: Some(1),
                stored: 2,
                order,
                failure,
                scope: Scope::Device,
            },
            Stmt::If {
                cond: E::Local(2),
                then: Block(won),
                els: Block(vec![]),
            },
            Stmt::If {
                cond: E::Binary(
                    CmpNe,
                    Box::new(E::Local(1)),
                    Box::new(c(u64::from(SENTINEL))),
                ),
                then: Block(vec![Stmt::Break]),
                els: Block(vec![]),
            },
        ]),
    }
}

/// The kernel (`U32`), every exchange at the given orders.
#[must_use]
pub fn kernel_with(order: MemoryOrder, failure: MemoryOrder) -> KernelFn {
    build(order, failure, true)
}

/// The kernel without the winner count (no `AtomicRmw`), for a target whose own dialect spells no read-modify-write.
#[must_use]
pub fn kernel_without_count() -> KernelFn {
    build(MemoryOrder::Relaxed, MemoryOrder::Relaxed, false)
}

fn build(order: MemoryOrder, failure: MemoryOrder, count: bool) -> KernelFn {
    let tid = || E::Local(0);
    let desired = || E::Add(Box::new(tid()), Box::new(c(1)));
    KernelFn::new(
        "cas_weak",
        U32,
        vec![Param::buffer("cells", U32, BufferRole::ReadWrite, Some(1))],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(Bool),
        ],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: E::Exec(ExecId::ThreadIdx(0)),
            },
            retry(cell(tid()), desired(), order, failure, false),
            retry(cell(c(64)), desired(), order, failure, count),
        ]),
    )
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
}

/// The kernel at relaxed/relaxed.
#[must_use]
pub fn kernel() -> KernelFn {
    kernel_with(MemoryOrder::Relaxed, MemoryOrder::Relaxed)
}

/// Whether `cells` is what the kernel leaves.
pub fn holds(cells: &[u32]) -> Result<(), String> {
    if cells.len() != CELLS {
        return Err(format!("{} cells, want {CELLS}", cells.len()));
    }
    for t in 0..THREADS {
        if cells[t as usize] != t + 1 {
            return Err(format!("cell {t} is {}, want {}", cells[t as usize], t + 1));
        }
    }
    if !(1..=THREADS).contains(&cells[64]) {
        return Err(format!("cell 64 is {}, want 1..={THREADS}", cells[64]));
    }
    if cells[65] != SENTINEL + 1 {
        return Err(format!(
            "cell 65 is {}, want {} (one winner)",
            cells[65],
            SENTINEL + 1
        ));
    }
    Ok(())
}
