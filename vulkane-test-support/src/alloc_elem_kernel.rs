// SPDX-License-Identifier: MIT OR Apache-2.0
//! An `F32` kernel with a shared array of another element type: every thread rounds its input to a half, stores the
//! half in an `F16` workgroup array, waits at a barrier, reads the half its neighbour stored and widens it back to
//! `F32`. `out[t] = f32(f16(a[t ^ 1]))`.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{F16, F32, U32};

use crate::cast_kernel::{f16_decode, f16_round};

/// Threads launched (one block) and cells of the half array.
pub const THREADS: u32 = 256;

fn cast(e: E, to: unpopped_vocab::ElementKind) -> E {
    E::Cast(
        Box::new(e),
        CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

fn logical(buffer: u32, local: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Local(local)],
    }
}

fn alloc(index: u32) -> Place {
    Place::Alloc {
        alloc: 0,
        index: E::Local(index),
    }
}

/// The kernel: buffers `a`, `partner` and `out`, one `F16` shared array `halves`.
pub fn half_scratch_kernel() -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Load {
            local: 1,
            place: logical(0, 0),
        },
        Stmt::Store {
            place: alloc(0),
            value: cast(E::Local(1), F16),
        },
        Stmt::Barrier {
            scope: unpopped::exec::Scope::Block,
            kind: BarrierKind::Full,
        },
        Stmt::Load {
            local: 2,
            place: logical(1, 0),
        },
        Stmt::Load {
            local: 3,
            place: alloc(2),
        },
        Stmt::Store {
            place: logical(2, 0),
            value: cast(E::Local(3), F32),
        },
    ];
    let locals = vec![
        LocalDecl::scalar(U32),
        LocalDecl::scalar(F32),
        LocalDecl::scalar(U32),
        LocalDecl::scalar(F16),
    ];
    let mut k = KernelFn::new(
        "half_scratch",
        F32,
        vec![
            Param::buffer("a", F32, BufferRole::Read, Some(1)),
            Param::buffer("partner", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    );
    k.allocs = vec![AllocDecl::new(
        "halves",
        MemorySpace::Shared,
        F16,
        Extent::Static(THREADS),
    )];
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// The cell each thread reads after the barrier: its neighbour's.
pub fn partner() -> Vec<u32> {
    (0..THREADS).map(|t| t ^ 1).collect()
}

/// The inputs: finite values, most of them not exact halves, so the rounding through the half array shows.
pub fn input() -> Vec<f32> {
    (0..THREADS)
        .map(|i| (i as f32 - 100.0) * 0.123_456_79 + 1e-3)
        .collect()
}

/// What `out[t]` holds, as `f32` bits.
pub fn expected(a: &[f32], t: usize) -> u32 {
    let v = a[t ^ 1];
    f16_decode(f16_round(f64::from(v), false)).to_bits()
}
