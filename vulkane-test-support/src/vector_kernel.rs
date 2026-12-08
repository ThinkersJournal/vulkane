// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed values (`vec2` / `vec3` / `vec4`: `LocalDecl::packed`, `Pack`, `Extract`) in an `F32` kernel, shared by
//! the SPIR-V and GLSL tests:
//!
//! ```text
//! x = a[t]; y = b[t]
//! v = Pack(x, y)                       // lanes 2;  lanes 3, 4: the first lanes of (x, y, x + y, x - y)
//! v = v * v + v                        // lanes 2;  lanes 3, 4: Max(v * v, v), lane-wise, NaN-propagating
//! v = Pack(v[1], v[0])                 // lanes 4: Pack(v[1], v[0], v[3], v[2]): a lane swap that reads
//!                                      // the lanes it overwrites; lanes 3 rotates: (v[1], v[2], v[0])
//! out[t] = v[LANE]
//! ```
//!
//! The kernel stores one lane, so a device run per lane reads all of them. Data holds NaN, infinities,
//! signed zeros, a denormal and the fusion pair; the host reference is native `f32`. Mutants (each must
//! differ from the reference somewhere): a fused multiply-add, no lane swap, and the swap done lane by
//! lane in place (both lanes end up `w[1]`).

use crate::cast_kernel::{f16_decode, f16_round};
use crate::half_kernel::PAIRS as HALF_PAIRS;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind::{self, F32};

/// Threads launched.
pub const THREADS: usize = 256;

/// The `(a, b)` float input pairs, cycled over the threads.
pub const PAIRS: [(f32, f32); 14] = [
    (0.1, 3.0),
    (1e-30, 1e-10),
    (16_777_217.0, 1.0),
    (f32::NAN, 1.0),
    (f32::INFINITY, 0.0),
    (-0.0, 1.0),
    (1.0, f32::NAN),
    (-0.5, 2.0),
    (1.5, -2.5),
    (3.4e38, 10.0),
    (1.000_000_1, 1.000_000_1),
    (0.333_333_34, -0.333_333_34),
    (1e-40, 2.0),
    (2.0, 1e-40),
];

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Exec(ExecId::ThreadIdx(0))],
    }
}

fn lane(local: u32, k: u8) -> E {
    E::Extract(Box::new(E::Local(local)), k)
}

/// The source lane of each lane of the reordered vector.
fn order(lanes: u8) -> Vec<u8> {
    match lanes {
        2 => vec![1, 0],
        3 => vec![1, 2, 0],
        _ => vec![1, 0, 3, 2],
    }
}

/// The kernel for `lanes` (2, 3 or 4) storing lane `store` of the reordered vector.
pub fn vector_kernel(lanes: u8, store: u8) -> KernelFn {
    let (x, y) = (E::Local(0), E::Local(1));
    let packed = LocalDecl::packed(F32, lanes);
    let (mut init, w): (Vec<E>, E) = if lanes == 2 {
        (
            vec![x, y],
            E::Add(
                Box::new(E::Mul(Box::new(E::Local(2)), Box::new(E::Local(2)))),
                Box::new(E::Local(2)),
            ),
        )
    } else {
        (
            vec![
                x.clone(),
                y.clone(),
                E::Add(Box::new(x.clone()), Box::new(y.clone())),
                E::Sub(Box::new(x), Box::new(y)),
            ],
            E::Binary(
                BinaryOp::Max,
                Box::new(E::Mul(Box::new(E::Local(2)), Box::new(E::Local(2)))),
                Box::new(E::Local(2)),
            ),
        )
    };
    init.truncate(usize::from(lanes));
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Load {
            local: 1,
            place: at(1),
        },
        Stmt::Let {
            local: 2,
            init: E::Pack(init),
        },
        Stmt::Assign { local: 2, value: w },
        Stmt::Assign {
            local: 2,
            value: E::Pack(order(lanes).into_iter().map(|k| lane(2, k)).collect()),
        },
        Stmt::Store {
            place: at(2),
            value: lane(2, store),
        },
    ];
    let mut k = KernelFn::new(
        "vector",
        F32,
        vec![
            Param::buffer("a", F32, BufferRole::Read, Some(1)),
            Param::buffer("b", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32), LocalDecl::scalar(F32), packed],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]));
    k
}

/// The `F32` kernel with 2 or 4 lanes whose arithmetic is `Mul` and `Add` only (`v = v * v + v`),
/// so an emitter with native float vectors keeps it as one at four lanes too.
pub fn arith_kernel(lanes: u8, store: u8) -> KernelFn {
    let mut k = vector_kernel(lanes, store);
    let v = || Box::new(E::Local(2));
    k.body.0[3] = Stmt::Assign {
        local: 2,
        value: E::Add(Box::new(E::Mul(v(), v())), v()),
    };
    k
}

/// `(a words, b words, expected words)` of [`arith_kernel`] in native `f32`.
pub fn arith_data(lanes: u8, store: u8) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (mut a, mut b, mut want) = (vec![], vec![], vec![]);
    let source = usize::from(order(lanes)[usize::from(store)]);
    for t in 0..THREADS {
        let (x, y) = PAIRS[t % PAIRS.len()];
        let v = [x, y, x + y, x - y][source];
        a.push(x.to_bits());
        b.push(y.to_bits());
        want.push((v * v + v).to_bits());
    }
    (a, b, want)
}

/// [`vector_kernel`] with `v = fma(x, x, y)` in every lane, `x` and `y` splatted.
pub fn fma_kernel(lanes: u8, store: u8) -> KernelFn {
    let mut k = vector_kernel(lanes, store);
    let splat = |local: u32| Box::new(E::Pack(vec![E::Local(local); usize::from(lanes)]));
    k.body.0[3] = Stmt::Assign {
        local: 2,
        value: E::Fma(splat(0), splat(0), splat(1)),
    };
    k
}

/// [`arith_kernel`] with `v = Min(v * v, v)` or `Max(v * v, v)`: `v * v` ties `v` at the zeros and at
/// one, so `-0.0` shows which operand a tie takes, and the data's NaN shows propagation.
pub fn minmax_kernel(lanes: u8, store: u8, is_max: bool) -> KernelFn {
    let mut k = vector_kernel(lanes, store);
    let v = || Box::new(E::Local(2));
    let op = if is_max { BinaryOp::Max } else { BinaryOp::Min };
    k.body.0[3] = Stmt::Assign {
        local: 2,
        value: E::Binary(op, Box::new(E::Mul(v(), v())), v()),
    };
    k
}

/// `(a words, b words, expected words)` of [`minmax_kernel`]: NaN wins, else `v * v` on a tie.
pub fn minmax_data(lanes: u8, store: u8, is_max: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (mut a, mut b, mut want) = (vec![], vec![], vec![]);
    let source = usize::from(order(lanes)[usize::from(store)]);
    for t in 0..THREADS {
        let (x, y) = PAIRS[t % PAIRS.len()];
        let v = [x, y, x + y, x - y][source];
        let s = v * v;
        let first = if is_max { s >= v } else { s <= v };
        let r = if s.is_nan() {
            s
        } else if v.is_nan() || !first {
            v
        } else {
            s
        };
        a.push(x.to_bits());
        b.push(y.to_bits());
        want.push(r.to_bits());
    }
    (a, b, want)
}

/// [`same`], also accepting a signed zero where `want` is subnormal (a device that flushes).
pub fn same_or_flushed(got: &[u32], want: &[u32]) -> Result<(), String> {
    let flushed: Vec<u32> = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| {
            if f32::from_bits(w).is_subnormal() && g == w & 0x8000_0000 {
                w
            } else {
                g
            }
        })
        .collect();
    same(&flushed, want)
}

/// The integer kernel for `elem` (`I32` or `U32`) and `lanes` (2, 3 or 4), storing lane `store`:
/// `v = Pack(x, y, ..)`, `v = Max(Min(v * v + v - o, v), o)` with `o = Pack(y, x, ..)`, the same
/// reorder, `out[t] = v[store]`.
pub fn int_vector_kernel(elem: ElementKind, lanes: u8, store: u8) -> KernelFn {
    let mut k = vector_kernel(lanes, store);
    let v = || Box::new(E::Local(2));
    let other: Vec<E> = (0..lanes).map(|i| E::Local(u32::from(1 - i % 2))).collect();
    if lanes > 2 {
        k.body.0[2] = Stmt::Let {
            local: 2,
            init: E::Pack((0..lanes).map(|i| E::Local(u32::from(i % 2))).collect()),
        };
    }
    k.body.0[3] = Stmt::Assign {
        local: 2,
        value: E::Binary(
            BinaryOp::Max,
            Box::new(E::Binary(
                BinaryOp::Min,
                Box::new(E::Sub(
                    Box::new(E::Add(Box::new(E::Mul(v(), v())), v())),
                    Box::new(E::Pack(other.clone())),
                )),
                v(),
            )),
            Box::new(E::Pack(other)),
        ),
    };
    k.compute = elem;
    for (i, p) in k.params.iter_mut().enumerate() {
        let role = if i == 2 {
            BufferRole::Write
        } else {
            BufferRole::Read
        };
        *p = Param::buffer(["a", "b", "out"][i], elem, role, Some(1));
    }
    k.locals = vec![
        LocalDecl::scalar(elem),
        LocalDecl::scalar(elem),
        LocalDecl::packed(elem, lanes),
    ];
    k
}

/// `(a words, b words, expected words)` of [`int_vector_kernel`], wrapping at 32 bits.
pub fn int_data(elem: ElementKind, lanes: u8, store: u8) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    // Flipping the sign bit turns an unsigned comparison into the signed one.
    let bias = if elem == ElementKind::I32 {
        0x8000_0000u32
    } else {
        0
    };
    let min = |p: u32, q: u32| if (p ^ bias) <= (q ^ bias) { p } else { q };
    let max = |p: u32, q: u32| if (p ^ bias) >= (q ^ bias) { p } else { q };
    let (mut a, mut b, mut want) = (vec![], vec![], vec![]);
    for t in 0..THREADS as u32 {
        let (x, y) = (t.wrapping_mul(0x9e37_79b9), 0x8000_0001u32.wrapping_sub(t));
        let w: Vec<u32> = (0..lanes)
            .map(|i| {
                let (v, o) = if i % 2 == 0 { (x, y) } else { (y, x) };
                let r = v.wrapping_mul(v).wrapping_add(v).wrapping_sub(o);
                max(min(r, v), o)
            })
            .collect();
        a.push(x);
        b.push(y);
        want.push(w[usize::from(order(lanes)[usize::from(store)])]);
    }
    (a, b, want)
}

/// What a variant computes on the host.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Variant {
    Right,
    /// A fused multiply-add in the `lanes == 2` arithmetic.
    Fused,
    /// The vector is not swapped.
    NoSwap,
    /// The reorder is written lane by lane in place, so a later lane can read an already written one.
    InPlace,
}

fn max_prop(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if a >= b {
        a
    } else {
        b
    }
}

/// The lanes of `w` for input `(x, y)`.
fn w_lanes(lanes: u8, x: f32, y: f32, fused: bool) -> Vec<f32> {
    if lanes == 2 {
        let f = |v: f32| if fused { v.mul_add(v, v) } else { v * v + v };
        vec![f(x), f(y)]
    } else {
        [x, y, x + y, x - y]
            .iter()
            .take(usize::from(lanes))
            .map(|&v| max_prop(v * v, v))
            .collect()
    }
}

/// The value the kernel stores in lane `store` for `(x, y)` under `variant`.
pub fn host(lanes: u8, store: u8, x: f32, y: f32, variant: Variant) -> f32 {
    let w = w_lanes(lanes, x, y, variant == Variant::Fused);
    let order: Vec<usize> = order(lanes).into_iter().map(usize::from).collect();
    let mut v = w.clone();
    match variant {
        Variant::NoSwap => {}
        Variant::InPlace => {
            for (k, &src) in order.iter().enumerate() {
                v[k] = v[src];
            }
        }
        _ => {
            for (k, &src) in order.iter().enumerate() {
                v[k] = w[src];
            }
        }
    }
    v[usize::from(store)]
}

/// `(a words, b words, expected words)` for `lanes`, `store` and `variant`.
pub fn data(lanes: u8, store: u8, variant: Variant) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (mut a, mut bw, mut want) = (vec![], vec![], vec![]);
    for t in 0..THREADS {
        let (x, y) = PAIRS[t % PAIRS.len()];
        a.push(x.to_bits());
        bw.push(y.to_bits());
        want.push(host(lanes, store, x, y, variant).to_bits());
    }
    (a, bw, want)
}

/// Bit-exact, every NaN equal to every NaN.
pub fn same(got: &[u32], want: &[u32]) -> Result<(), String> {
    for (t, (g, w)) in got.iter().zip(want).enumerate() {
        let nan = |x: u32| f32::from_bits(x).is_nan();
        if !(nan(*g) && nan(*w)) && g != w {
            return Err(format!("thread {t}: got {g:#010x} want {w:#010x}"));
        }
    }
    Ok(())
}

/// [`arith_kernel`] (`op` `None`) or [`minmax_kernel`] (`Some(is_max)`) with every local and buffer of
/// `elem` (`F16` or `F64`) instead of `F32`.
pub fn wide_float_kernel(elem: ElementKind, lanes: u8, store: u8, op: Option<bool>) -> KernelFn {
    let k = match op {
        None => arith_kernel(lanes, store),
        Some(is_max) => minmax_kernel(lanes, store, is_max),
    };
    let params = ["a", "b", "out"]
        .into_iter()
        .zip([BufferRole::Read, BufferRole::Read, BufferRole::Write])
        .map(|(n, role)| Param::buffer(n, elem, role, Some(1)))
        .collect();
    let locals = vec![
        LocalDecl::scalar(elem),
        LocalDecl::scalar(elem),
        LocalDecl::packed(elem, lanes),
    ];
    let mut wide = KernelFn::new("vector", elem, params, locals, k.body);
    wide.launch = k.launch;
    wide
}

/// [`fma_kernel`] in an `elem` kernel; `lanes` 1 is the scalar `out = fma(x, x, y)`.
pub fn typed_fma_kernel(elem: ElementKind, lanes: u8, store: u8) -> KernelFn {
    let mut k = fma_kernel(lanes.max(2), store);
    if lanes == 1 {
        k.body.0.drain(2..5);
        k.body.0[2] = Stmt::Store {
            place: at(2),
            value: E::Fma(
                Box::new(E::Local(0)),
                Box::new(E::Local(0)),
                Box::new(E::Local(1)),
            ),
        };
    }
    let params = ["a", "b", "out"]
        .into_iter()
        .zip([BufferRole::Read, BufferRole::Read, BufferRole::Write])
        .map(|(n, role)| Param::buffer(n, elem, role, Some(1)))
        .collect();
    let mut locals = vec![LocalDecl::scalar(elem), LocalDecl::scalar(elem)];
    if lanes > 1 {
        locals.push(LocalDecl::packed(elem, lanes));
    }
    let mut typed = KernelFn::new("vector", elem, params, locals, k.body);
    typed.launch = k.launch;
    typed
}

/// `(a words, b words, expected words, fused words)` of [`wide_float_kernel`]. `F64` is native `f64`;
/// `F16` rounds to half after each operation (sums and products of halves are exact in `f64`). The
/// fused words are what `v * v + v` as one multiply-add gives (only meaningful for `op` `None`).
pub fn wide_float_data(
    elem: ElementKind,
    lanes: u8,
    store: u8,
    op: Option<bool>,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let half = elem == ElementKind::F16;
    let round = |v: f64| {
        if half {
            f64::from(f16_decode(f16_round(v, false)))
        } else {
            v
        }
    };
    let source = usize::from(order(lanes)[usize::from(store)]);
    let mut columns: [Vec<f64>; 4] = Default::default();
    for t in 0..THREADS {
        let (x, y) = if t % (HALF_PAIRS.len() + 1) == HALF_PAIRS.len() {
            // A fused multiply-add rounds this differently at the compute width.
            let v = if half {
                1.002_929_687_5
            } else {
                1.0 + 2f64.powi(-27)
            };
            (v, v)
        } else {
            HALF_PAIRS[t % (HALF_PAIRS.len() + 1)]
        };
        let (x, y) = (round(x), round(y));
        let v = [x, y, round(x + y), round(x - y)][source];
        let s = round(v * v);
        let want = match op {
            None => round(s + v),
            Some(is_max) => {
                let first = if is_max { s >= v } else { s <= v };
                if s.is_nan() {
                    s
                } else if v.is_nan() || !first {
                    v
                } else {
                    s
                }
            }
        };
        for (column, value) in columns.iter_mut().zip([x, y, want, round(v.mul_add(v, v))]) {
            column.push(value);
        }
    }
    let words = |values: &[f64]| -> Vec<u32> {
        if half {
            values
                .chunks(2)
                .map(|c| {
                    u32::from(f16_round(c[0], false)) | (u32::from(f16_round(c[1], false)) << 16)
                })
                .collect()
        } else {
            values
                .iter()
                .flat_map(|v| [v.to_bits() as u32, (v.to_bits() >> 32) as u32])
                .collect()
        }
    };
    let [a, b, want, fused] = columns.map(|c| words(&c));
    (a, b, want, fused)
}

/// [`same`] for `elem` (`F16` or `F64`) word streams.
pub fn wide_float_same(elem: ElementKind, got: &[u32], want: &[u32]) -> Result<(), String> {
    if elem == ElementKind::F16 {
        return crate::half_kernel::same(got, want);
    }
    let value = |c: &[u32]| f64::from_bits(u64::from(c[0]) | (u64::from(c[1]) << 32));
    for (i, (g, w)) in got.chunks(2).zip(want.chunks(2)).enumerate() {
        let (g, w) = (value(g), value(w));
        if g.to_bits() != w.to_bits() && !(g.is_nan() && w.is_nan()) {
            return Err(format!("element {i}: got {g:e}, want {w:e}"));
        }
    }
    Ok(())
}
