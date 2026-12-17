// SPDX-License-Identifier: MIT OR Apache-2.0
//! The dense half-in, `f32`-accumulate `Mma` test kernel and its host oracle. Each lane loads its fragment values
//! (A: 8, B: 4, C: 4), one value per buffer indexed by the lane, runs the atom and stores one value of its D fragment
//! (`out_v`) to `out[lane]`. The oracle builds the logical matrices from the atom's own id maps, multiplies in `f64`
//! and rounds once to `f32`.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr as E};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind::{F16, F32, U32};

/// Lanes of the atom and threads of the block.
pub const LANES: u32 = 32;

fn lane() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![lane()],
    }
}

fn frag(alloc: u32, v: u32) -> Place {
    Place::Alloc {
        alloc,
        index: E::ConstInt(i128::from(v), U32),
    }
}

/// The kernel storing value `out_v` of the D fragment. Buffers: `a0..a7`, `b0..b3`, `c0..c3`, `out`.
pub fn mma_kernel(atom: &MmaAtom, threads: u32, out_v: u32) -> KernelFn {
    let (na, nb, nc) = (atom.values(0), atom.values(1), atom.values(2));
    let mut params = Vec::new();
    for (prefix, n) in [("a", na), ("b", nb), ("c", nc)] {
        for v in 0..n {
            params.push(Param::buffer(
                format!("{prefix}{v}"),
                F32,
                BufferRole::Read,
                Some(1),
            ));
        }
    }
    params.push(Param::buffer("out", F32, BufferRole::Write, Some(1)));
    let mut body = Vec::new();
    let mut locals = Vec::new();
    let mut buffer = 0u32;
    for (alloc, n, half) in [(0u32, na, true), (1, nb, true), (2, nc, false)] {
        for v in 0..n {
            let l = u32::try_from(locals.len()).expect("few locals");
            locals.push(LocalDecl::scalar(F32));
            body.push(Stmt::Load {
                local: l,
                place: at(buffer),
            });
            buffer += 1;
            let value = if half {
                E::Cast(
                    Box::new(E::Local(l)),
                    CastSpec {
                        to: F16,
                        round: RoundMode::NearestEven,
                        sat: Saturation::Wrap,
                    },
                )
            } else {
                E::Local(l)
            };
            body.push(Stmt::Store {
                place: frag(alloc, v),
                value,
            });
        }
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![],
    });
    let l = u32::try_from(locals.len()).expect("few locals");
    locals.push(LocalDecl::scalar(F32));
    body.push(Stmt::Load {
        local: l,
        place: frag(3, out_v),
    });
    body.push(Stmt::Store {
        place: at(buffer),
        value: E::Local(l),
    });
    let private =
        |name: &str, elem, n| AllocDecl::new(name, MemorySpace::Private, elem, Extent::Static(n));
    KernelFn::new("mma_k", F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([threads, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
        .with_allocs(vec![
            private("fa", F16, na),
            private("fb", F16, nb),
            private("fc", F32, nc),
            private("fd", F32, nc),
        ])
}

/// The three launch cases: small positive values; a zero accumulator; the largest finite half in A and B over a
/// large accumulator.
pub const CASES: usize = 3;

/// The logical value of cell `id` of matrix `which` (0 = A, 1 = B, 2 = C) in `case`; every A and B value is exactly a half.
fn logical(case: usize, which: usize, id: u32) -> f32 {
    let i = id as i32;
    match (case, which) {
        (2, 0 | 1) => 65504.0,
        (2, _) => 1.0e9,
        (_, 0) => ((i * 7) % 13 - 6) as f32 / 8.0,
        (_, 1) => ((i * 5) % 11 - 5) as f32 / 4.0,
        (1, _) => 0.0,
        (_, _) => (i % 9) as f32 * 0.5,
    }
}

/// The input buffers of `case`, in the kernel's parameter order, each one value per lane, as `f32` bits.
pub fn inputs(atom: &MmaAtom, case: usize) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for which in 0..3 {
        for v in 0..atom.values(which) {
            out.push(
                (0..LANES)
                    .map(|l| {
                        let id = atom.id(which, l, v).expect("a fragment cell");
                        logical(case, which, id).to_bits()
                    })
                    .collect(),
            );
        }
    }
    out
}

/// The exact `D` of `case` per lane and D value: `expected[v][lane]`, rounded once to `f32`.
pub fn expected(atom: &MmaAtom, case: usize) -> Vec<Vec<f32>> {
    let a = |m: u32, k: u32| f64::from(logical(case, 0, k * 16 + m));
    let b = |k: u32, n: u32| f64::from(logical(case, 1, n * 16 + k));
    let c = |m: u32, n: u32| f64::from(logical(case, 2, n * 16 + m));
    (0..atom.values(2))
        .map(|v| {
            (0..LANES)
                .map(|l| {
                    let id = atom.id(2, l, v).expect("a fragment cell");
                    let (m, n) = (id % 16, id / 16);
                    let dot: f64 = (0..16).map(|k| a(m, k) * b(k, n)).sum();
                    (dot + c(m, n)) as f32
                })
                .collect()
        })
        .collect()
}

/// The distance in `f32` steps between `x` and `y` (0 when equal; a NaN or mismatched infinity is far).
pub fn ulps(x: f32, y: f32) -> u32 {
    if x.is_nan() || y.is_nan() {
        return u32::MAX;
    }
    let key = |v: f32| {
        let b = v.to_bits() as i32;
        if b < 0 { i32::MIN - b } else { b }
    };
    key(x).abs_diff(key(y))
}
