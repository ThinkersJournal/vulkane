// SPDX-License-Identifier: MIT OR Apache-2.0
//! The float workgroup-array atomic test kernel (ROADMAP 8d). In each of [`BLOCKS`] blocks every
//! thread zeroes a two-cell `Shared` array (an atomic exchange), then after a barrier adds `1.0` to
//! cell 0 and exchanges [`EXCHANGED`] into cell 1, and after a second barrier exchanges
//! `cell0 + cell1` into `out[block]`: exactly `BLOCK + 7.5` only if no add was lost and the exchange
//! landed. No branch and no integer arithmetic, which the GLSL emitter declines in a float kernel.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    AtomicOp, BarrierKind, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt,
};
use unpopped_vocab::ElementKind::{self, U32};

/// Threads per workgroup.
pub const BLOCK: u32 = 64;
/// Workgroups launched.
pub const BLOCKS: u32 = 16;
/// The value every thread exchanges into cell 1.
pub const EXCHANGED: f64 = 7.5;

/// The output cells a correct run leaves.
pub fn expected() -> Vec<f64> {
    vec![f64::from(BLOCK) + EXCHANGED; BLOCKS as usize]
}

/// The kernel over `ty` (`F32` or `F64`).
pub fn atomic_shared_float_kernel(ty: ElementKind) -> KernelFn {
    let shared = |i: i64| Place::Alloc {
        alloc: 0,
        index: E::ConstInt(i128::from(i), U32),
    };
    let rmw = |op, place, value, scope| Stmt::AtomicRmw {
        op,
        place,
        value,
        old: None,
        order: MemoryOrder::Relaxed,
        scope,
    };
    let barrier = || Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    };
    let zero = |i| rmw(AtomicOp::Exchange, shared(i), E::Const(0.0), Scope::Block);
    let load = |local, i| Stmt::Load {
        local,
        place: shared(i),
    };
    let body = vec![
        zero(0),
        zero(1),
        barrier(),
        rmw(AtomicOp::Add, shared(0), E::Const(1.0), Scope::Block),
        rmw(
            AtomicOp::Exchange,
            shared(1),
            E::Const(EXCHANGED),
            Scope::Block,
        ),
        barrier(),
        load(0, 0),
        load(1, 1),
        rmw(
            AtomicOp::Exchange,
            Place::Logical {
                buffer: 0,
                coords: vec![E::Exec(ExecId::BlockIdx(0))],
            },
            E::Add(Box::new(E::Local(0)), Box::new(E::Local(1))),
            Scope::Device,
        ),
    ];
    let mut k = KernelFn::new(
        "shared_float_atomics",
        ty,
        vec![Param::buffer("cells", ty, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(ty); 2],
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
