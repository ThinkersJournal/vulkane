// SPDX-License-Identifier: MIT OR Apache-2.0
//! The 64-bit workgroup-array atomic test kernel (ROADMAP 8d). In each of [`BLOCKS`] blocks, thread 0
//! zeroes a two-cell `Shared` array, every thread of the block updates it, and after a barrier thread 0
//! copies both cells to the output buffer at `[2 * block]` and `[2 * block + 1]`:
//!
//! - cell 0: `Add (2^32 + 1)`, which ends at `BLOCK * (2^32 + 1)` only if no update is lost and the add
//!   is 64 bits wide;
//! - cell 1: `Max (gid + 2^40)`, which ends at the block's largest id plus `2^40`.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::BinaryOp::CmpEq;
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt,
};
use unpopped_vocab::ElementKind;

/// Threads per workgroup.
pub const BLOCK: u32 = 64;
/// Workgroups launched.
pub const BLOCKS: u32 = 16;
/// The per-thread addend: every add crosses the 32-bit boundary.
pub const ADDEND: u64 = (1 << 32) + 1;

/// The output cells (as `u64`) a correct run leaves.
pub fn expected() -> Vec<u64> {
    (0..u64::from(BLOCKS))
        .flat_map(|b| {
            let last = b * u64::from(BLOCK) + u64::from(BLOCK) - 1;
            [u64::from(BLOCK) * ADDEND, last + (1 << 40)]
        })
        .collect()
}

/// The kernel over `ty` (`I64` or `U64`).
pub fn atomic_shared_wide_kernel(ty: ElementKind) -> KernelFn {
    let c = |v: i64| E::ConstInt(i128::from(v), ty);
    let add = |a: E, b: E| E::Add(Box::new(a), Box::new(b));
    let mul = |a: E, b: E| E::Mul(Box::new(a), Box::new(b));
    let cast = |e: E| {
        E::Cast(
            Box::new(e),
            CastSpec {
                to: ty,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        )
    };
    let shared = |i: i64| Place::Alloc {
        alloc: 0,
        index: c(i),
    };
    let out = |i: i64| Place::Logical {
        buffer: 0,
        coords: vec![add(mul(cast(E::Exec(ExecId::BlockIdx(0))), c(2)), c(i))],
    };
    let barrier = || Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    };
    let first = |then: Vec<Stmt>| Stmt::If {
        cond: E::Binary(CmpEq, Box::new(E::Local(1)), Box::new(c(0))),
        then: Block(then),
        els: Block(vec![]),
    };
    let rmw = |op, i, value| Stmt::AtomicRmw {
        op,
        place: shared(i),
        value,
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Block,
    };
    let zero = |i| Stmt::Store {
        place: shared(i),
        value: c(0),
    };
    let gid = add(
        mul(cast(E::Exec(ExecId::BlockIdx(0))), c(i64::from(BLOCK))),
        E::Local(1),
    );
    let body = vec![
        Stmt::Let {
            local: 1,
            init: cast(E::Exec(ExecId::ThreadIdx(0))),
        },
        Stmt::Let {
            local: 0,
            init: gid,
        },
        first(vec![zero(0), zero(1)]),
        barrier(),
        rmw(AtomicOp::Add, 0, c((1 << 32) + 1)),
        rmw(AtomicOp::Max, 1, add(E::Local(0), c(1 << 40))),
        barrier(),
        first(vec![
            Stmt::Load {
                local: 2,
                place: shared(0),
            },
            Stmt::Store {
                place: out(0),
                value: E::Local(2),
            },
            Stmt::Load {
                local: 3,
                place: shared(1),
            },
            Stmt::Store {
                place: out(1),
                value: E::Local(3),
            },
        ]),
    ];
    let mut k = KernelFn::new(
        "shared_atomics64",
        ty,
        vec![Param::buffer("cells", ty, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(ty); 4],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([BLOCK, 1, 1], [BLOCKS, 1, 1]));
    k.allocs = vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        ty,
        Extent::Static(2),
    )];
    k
}
