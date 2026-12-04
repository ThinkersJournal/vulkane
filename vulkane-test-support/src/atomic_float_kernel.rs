// SPDX-License-Identifier: MIT OR Apache-2.0
//! The float atomic test kernel (ROADMAP 8d): 16 blocks of 64 threads on a two-cell `ReadWrite` buffer
//! pre-filled with the harness fill `0xAAAA_AAAA` (read as a float, a tiny negative number that one
//! `+ 1.0` rounds away):
//!
//! - cell 0: `Add 1.0` from every thread, so it ends at exactly 1024.0 only if no update is lost;
//! - cell 1: `Exchange 7.5` from every thread, so it ends at 7.5.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{AtomicOp, Block, BufferRole, KernelFn, MemoryOrder, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{self, U32};

/// Threads per workgroup.
pub const BLOCK: u32 = 64;
/// Workgroups launched.
pub const BLOCKS: u32 = 16;
/// Threads launched in total, which is what cell 0 ends at.
pub const THREADS: u32 = BLOCK * BLOCKS;
/// The value every thread exchanges into cell 1.
pub const EXCHANGED: f64 = 7.5;

/// The kernel over `ty` (`F32` or `F64`).
pub fn atomic_float_kernel(ty: ElementKind) -> KernelFn {
    let rmw = |op, i, value| Stmt::AtomicRmw {
        op,
        place: Place::Logical {
            buffer: 0,
            coords: vec![E::ConstInt(i, U32)],
        },
        value: E::Const(value),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    };
    let mut k = KernelFn::new(
        "float_atomics",
        ty,
        vec![Param::buffer("cells", ty, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![
            rmw(AtomicOp::Add, 0, 1.0),
            rmw(AtomicOp::Exchange, 1, EXCHANGED),
        ]),
    );
    k.launch = Some(LaunchShape::new([BLOCK, 1, 1], [BLOCKS, 1, 1]));
    k
}
