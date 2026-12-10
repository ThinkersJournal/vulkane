// SPDX-License-Identifier: MIT OR Apache-2.0
//! The op spellers: each emits SPIR-V instructions into the builder and returns the result id.

use std::collections::HashMap;

use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{StorageClass, Word};
use unpopped::backend::{Decline, DeclinedOp, IntOp, LowerError, Spelling, VectorOp};
use unpopped::ir::{ArithOp, BinaryOp, UnaryOp};
use unpopped_vocab::ElementKind;

use crate::accuracy::{arith_refusal, binary_refusal, unary_refusal};
use crate::cast::Rte;
use crate::family::Family;
use crate::operands::{is_wide_value, type_of};

/// GLSL.std.450 instruction numbers this backend uses, from `extinst.glsl.std.450.grammar.json`
/// (SPIR-V Headers, Vulkan SDK 1.4.350). `rspirv` 0.13 ships no enum for them.
#[derive(Copy, Clone, Debug)]
#[repr(u32)]
pub(crate) enum GLOp {
    RoundEven = 2,
    Trunc = 3,
    FAbs = 4,
    Floor = 8,
    Ceil = 9,
    Sin = 13,
    Cos = 14,
    Tan = 15,
    Asin = 16,
    Acos = 17,
    Atan = 18,
    Sinh = 19,
    Cosh = 20,
    Tanh = 21,
    Atan2 = 25,
    Pow = 26,
    Exp = 27,
    Log = 28,
    Exp2 = 29,
    Log2 = 30,
    Sqrt = 31,
    InverseSqrt = 32,
    UMin = 38,
    SMin = 39,
    UMax = 41,
    SMax = 42,
    NMin = 79,
    NMax = 80,
    FindUMsb = 75,
}

/// Unary ops that are one GLSL.std.450 call **and** defined at 64 bits.
const GL_UNARY_WIDE: &[(UnaryOp, GLOp)] = &[
    (UnaryOp::Abs, GLOp::FAbs),
    (UnaryOp::Sqrt, GLOp::Sqrt),
    (UnaryOp::Floor, GLOp::Floor),
    (UnaryOp::Ceil, GLOp::Ceil),
    // Round half to even, matching `rintf`.
    (UnaryOp::Round, GLOp::RoundEven),
    (UnaryOp::Trunc, GLOp::Trunc),
];

/// Unary ops that are one GLSL.std.450 call but are **not** defined at 64 bits.
const GL_UNARY_NARROW: &[(UnaryOp, GLOp)] = &[
    (UnaryOp::Rsqrt, GLOp::InverseSqrt),
    (UnaryOp::Exp, GLOp::Exp),
    (UnaryOp::Log, GLOp::Log),
    (UnaryOp::Tanh, GLOp::Tanh),
    (UnaryOp::Sin, GLOp::Sin),
    (UnaryOp::Cos, GLOp::Cos),
    (UnaryOp::Exp2, GLOp::Exp2),
    (UnaryOp::Log2, GLOp::Log2),
    (UnaryOp::Sinh, GLOp::Sinh),
    (UnaryOp::Cosh, GLOp::Cosh),
    (UnaryOp::Tan, GLOp::Tan),
    (UnaryOp::Asin, GLOp::Asin),
    (UnaryOp::Acos, GLOp::Acos),
    (UnaryOp::Atan, GLOp::Atan),
];

/// Binary ops that are one GLSL.std.450 call and defined at 64 bits: the NaN-suppressing min/max.
const GL_BINARY_WIDE: &[(BinaryOp, GLOp)] = &[
    (BinaryOp::FmaxIeee, GLOp::NMax),
    (BinaryOp::FminIeee, GLOp::NMin),
];

/// Binary ops that are one GLSL.std.450 call but not defined at 64 bits.
const GL_BINARY_NARROW: &[(BinaryOp, GLOp)] =
    &[(BinaryOp::Pow, GLOp::Pow), (BinaryOp::Atan2, GLOp::Atan2)];

/// Ops declined with the Slang emitter's set: no base-profile intrinsic, each needs a polyfill.
const POLYFILL_UNARY: &[UnaryOp] = &[
    UnaryOp::Erf,
    UnaryOp::Erfc,
    UnaryOp::Gelu,
    UnaryOp::Lgamma,
    UnaryOp::Cbrt,
    UnaryOp::Asinh,
    UnaryOp::Acosh,
    UnaryOp::Atanh,
];

fn lookup<K: PartialEq>(table: &[(K, GLOp)], key: &K) -> Option<GLOp> {
    table.iter().find(|(k, _)| k == key).map(|&(_, g)| g)
}

pub(crate) fn lo<T, E: std::fmt::Display>(r: Result<T, E>) -> Result<T, LowerError> {
    r.map_err(|e| LowerError::UnsupportedOp {
        detail: format!("spirv builder: {e}"),
    })
}

fn sp(w: Word) -> Spelling {
    Spelling::Spelled(w.to_string())
}

fn decline_unary(op: UnaryOp, dtype: ElementKind, why: &str) -> Spelling {
    Spelling::Declined(Decline::UnsupportedDtypeForOp {
        op: DeclinedOp::Unary(op),
        dtype,
        why: why.to_string(),
    })
}

fn decline_binary(op: BinaryOp, dtype: ElementKind, why: &str) -> Spelling {
    Spelling::Declined(Decline::UnsupportedDtypeForOp {
        op: DeclinedOp::Binary(op),
        dtype,
        why: why.to_string(),
    })
}

fn decline_index(op: IntOp, t: ElementKind) -> Spelling {
    Spelling::Declined(Decline::UnsupportedDtypeForOp {
        op: DeclinedOp::Integer,
        dtype: t,
        why: format!(
            "an integer {op:?} at {t:?} is not lowered: only 32-bit index add, subtract and multiply are"
        ),
    })
}

/// The names `lower_dag` gives hoisted shared nodes (`tmpN`) and the result id each stands for.
#[derive(Default)]
pub(crate) struct Temps(HashMap<String, Word>);

impl Temps {
    /// The result id an operand spelling stands for: a decimal id, or a hoisted `tmpN`.
    pub(crate) fn resolve(&self, s: &str) -> Word {
        match self.0.get(s) {
            Some(&w) => w,
            None => s
                .parse()
                .expect("operand spellings are SPIR-V result ids or recorded temporaries"),
        }
    }

    pub(crate) fn insert(&mut self, name: &str, id: Word) {
        self.0.insert(name.to_string(), id);
    }
}

/// The plan path's storage buffers and element index; a kernel has none of its own here.
pub(crate) struct PlanIo {
    pub(crate) zero_u32: Word,
    pub(crate) inputs: Vec<Word>,
    pub(crate) index: Word,
}

impl PlanIo {
    /// Load `input{k}[i]`.
    pub(crate) fn load_input(
        &self,
        b: &mut Builder,
        t: Word,
        k: u8,
    ) -> Result<Spelling, LowerError> {
        let var = self.inputs[usize::from(k)];
        let ptr_t = b.type_pointer(None, StorageClass::StorageBuffer, t);
        let ptr = lo(b.access_chain(ptr_t, None, var, [self.zero_u32, self.index]))?;
        Ok(sp(lo(b.load(t, None, ptr, None, []))?))
    }

    /// Store `value` to `output[i]` and close the function.
    pub(crate) fn store_and_return(
        &self,
        b: &mut Builder,
        t: Word,
        output: Word,
        value: Word,
    ) -> Result<(), LowerError> {
        let ptr_t = b.type_pointer(None, StorageClass::StorageBuffer, t);
        let dst = lo(b.access_chain(ptr_t, None, output, [self.zero_u32, self.index]))?;
        lo(b.store(dst, value, None, []))?;
        lo(b.ret())?;
        lo(b.end_function())
    }
}

/// The module under construction plus the ids every speller needs.
pub(crate) struct Em {
    pub(crate) b: Builder,
    pub(crate) fam: Family,
    pub(crate) dtype: ElementKind,
    /// Whether 32-bit integer constants of the other signedness are exact leaves (a viewed kernel's counters).
    pub(crate) int_leaves: bool,
    pub(crate) glsl: Word,
    pub(crate) t: Word,
    pub(crate) boolean: Word,
    pub(crate) io: PlanIo,
    /// The `temp` seam records the hoisted names here.
    pub(crate) temps: Temps,
    /// A kernel (`lower_kernel`) rather than a plan: float ops are lowered only where the Vulkan
    /// accuracy bound is no looser than the contract tier (`accuracy.rs`).
    pub(crate) strict: bool,
    /// Whether a conversion needs `RoundingModeRTE` at 16 / 32 / 64 bits (see `cast.rs`).
    pub(crate) rte: Rte,
}

impl Em {
    pub(crate) fn fconst(&mut self, v: f64) -> Word {
        match self.fam {
            Family::F64 => self.b.constant_bit64(self.t, v.to_bits()),
            Family::F16 => {
                let bits = crate::half::exact_bits(v).expect(
                    "a half constant the emitter makes is exact (`constant` checks literals)",
                );
                self.b.constant_bit32(self.t, u32::from(bits))
            }
            _ => self.b.constant_bit32(self.t, (v as f32).to_bits()),
        }
    }

    fn gl(&mut self, op: GLOp, args: &[Word]) -> Result<Word, LowerError> {
        self.gl_on(self.t, op, args)
    }

    /// A GLSL.std.450 call whose result (and operands) are of type `ty`, not the compute dtype.
    pub(crate) fn gl_on(&mut self, ty: Word, op: GLOp, args: &[Word]) -> Result<Word, LowerError> {
        let ops: Vec<Operand> = args.iter().map(|&a| Operand::IdRef(a)).collect();
        lo(self.b.ext_inst(ty, None, self.glsl, op as u32, ops))
    }

    pub(crate) fn binary(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Result<Spelling, LowerError> {
        if self.fam.is_float() {
            FloatOps { em: self }.binary_fp(op, a, b)
        } else {
            IntOps { em: self }.binary_int(op, a, b)
        }
    }

    /// An integer constant of the compute dtype (`I32`/`U32`: the low 32 bits of `v`; `I64`/`U64`:
    /// all 64, `-1` being all ones).
    pub(crate) fn iconst(&mut self, v: i64) -> Word {
        if self.fam.is_wide() {
            self.b.constant_bit64(self.t, v as u64)
        } else {
            self.b.constant_bit32(self.t, v as u32)
        }
    }

    /// The integer type of `kind` and its zero: the compute dtype's own when `kind` is it, else a
    /// 64-bit integer for a 64-bit `kind` (a wide index) and a 32-bit one otherwise (the counters and
    /// execution ids of a float kernel).
    pub(crate) fn int_zero(&mut self, kind: ElementKind) -> (Word, Word) {
        if Family::of(kind) == Some(self.fam) {
            return (self.t, self.iconst(0));
        }
        let signed = Family::of(kind).is_some_and(Family::is_signed);
        if Family::of(kind).is_some_and(Family::is_wide) {
            let ty = self.b.type_int(64, u32::from(signed));
            return (ty, self.b.constant_bit64(ty, 0));
        }
        let ty = self.b.type_int(32, u32::from(signed));
        (ty, self.b.constant_bit32(ty, 0))
    }

    /// Wrapping `+`, `-` or `*` of two 32- or 64-bit integers that are not the compute dtype (indices).
    pub(crate) fn index_arith(
        &mut self,
        op: IntOp,
        t: ElementKind,
        args: &[Word],
    ) -> Result<Spelling, LowerError> {
        let (bits, signed) = match t {
            ElementKind::I32 => (32, 1),
            ElementKind::U32 => (32, 0),
            ElementKind::I64 => (64, 1),
            ElementKind::U64 => (64, 0),
            _ => return Ok(decline_index(op, t)),
        };
        let ty = self.b.type_int(bits, signed);
        let r = match (op, args) {
            (IntOp::Add, &[a, b]) => self.b.i_add(ty, None, a, b),
            (IntOp::Sub, &[a, b]) => self.b.i_sub(ty, None, a, b),
            (IntOp::Mul, &[a, b]) => self.b.i_mul(ty, None, a, b),
            _ => return Ok(decline_index(op, t)),
        };
        Ok(sp(lo(r)?))
    }

    pub(crate) fn arith(&mut self, op: ArithOp, a: Word, b: Word) -> Result<Spelling, LowerError> {
        let r = if self.fam.is_float() {
            FloatOps { em: self }.arith_float(op, a, b)?
        } else {
            IntOps { em: self }.arith_int(op, a, b)?
        };
        Ok(match r {
            Some(w) => sp(w),
            None => Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Arith(op),
                dtype: self.dtype,
                why: self
                    .strict
                    .then(|| arith_refusal(op))
                    .flatten()
                    .unwrap_or_else(|| "no SPIR-V spelling for this arithmetic op".to_string()),
            }),
        })
    }

    pub(crate) fn select(&mut self, c: Word, a: Word, b: Word) -> Result<Spelling, LowerError> {
        if !self.fam.is_float() {
            // `c != 0`, the integer twin of the float form below (an integer has no NaN).
            let zero = if is_wide_value(&self.b, c) && !self.fam.is_wide() {
                self.int_zero(ElementKind::U64).1
            } else {
                self.iconst(0)
            };
            let cond = lo(self.b.i_not_equal(self.boolean, None, c, zero))?;
            return Ok(sp(lo(self.b.select(self.t, None, cond, a, b))?));
        }
        // `c != 0.0`, unordered: a NaN condition selects `a`, as the Slang speller's `!=` does.
        let zero = self.fconst(0.0);
        let cond = lo(self.b.f_unord_not_equal(self.boolean, None, c, zero))?;
        Ok(sp(lo(self.b.select(self.t, None, cond, a, b))?))
    }

    /// A constant as a SPIR-V constant id. NaN and the infinities keep their IEEE bit patterns,
    /// so no C macro spelling is involved.
    pub(crate) fn constant(&mut self, v: f64) -> Spelling {
        if !self.fam.is_float() {
            // An f64 literal in an integer kernel would be a silent float-to-int conversion; the
            // plan gate rejects it, and this is the typed backstop (an integer literal is `ConstInt`).
            return Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Integer,
                dtype: self.dtype,
                why: "a float `Const` in an integer kernel; use `ConstInt`".to_string(),
            });
        }
        if self.fam == Family::F16 && crate::half::exact_bits(v).is_none() {
            return Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Kernel,
                dtype: self.dtype,
                why: format!(
                    "the literal {v} is not exactly an F16 value, and a kernel does not round a literal"
                ),
            });
        }
        if self.fam == Family::Bf16 && !crate::half::bf16_exact(v) {
            return Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Kernel,
                dtype: self.dtype,
                why: format!(
                    "the literal {v} is not exactly a Bf16 value, and a kernel does not round a literal"
                ),
            });
        }
        sp(self.fconst(v))
    }

    /// An exact integer constant (`ScalarExpr::ConstInt`) at the integer compute dtype. A leaf of
    /// another type, or a value the dtype cannot hold exactly, is declined, not truncated.
    pub(crate) fn constant_int(&mut self, v: i64, t: ElementKind) -> Spelling {
        let other = self.int_leaves && t != self.dtype;
        if other && matches!(t, ElementKind::I64 | ElementKind::U64) {
            let signed = t == ElementKind::I64;
            if signed || v >= 0 {
                let ty = self.b.type_int(64, u32::from(signed));
                return sp(self.b.constant_bit64(ty, v as u64));
            }
        }
        if (self.fam.is_float() || other) && matches!(t, ElementKind::I32 | ElementKind::U32) {
            // A float kernel's integers are its loop counters and indices: 32-bit leaves.
            let signed = t == ElementKind::I32;
            let fits = if signed {
                i32::try_from(v).is_ok()
            } else {
                u32::try_from(v).is_ok()
            };
            if fits {
                let ty = self.b.type_int(32, u32::from(signed));
                return sp(self.b.constant_bit32(ty, v as u32));
            }
        }
        let fits = match self.fam {
            Family::I32 => i32::try_from(v).is_ok(),
            Family::U32 => u32::try_from(v).is_ok(),
            Family::I64 => true,
            Family::U64 => v >= 0,
            _ => false,
        };
        if t != self.dtype || !fits {
            return Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Integer,
                dtype: self.dtype,
                why: format!("ConstInt({v}, {t:?}) is not exact at {:?}", self.dtype),
            });
        }
        sp(self.iconst(v))
    }
}

impl Em {
    /// `a * b + c` with one rounding: `OpFmaKHR` (`SPV_KHR_fma`) over scalars or vectors of type `ty`. GLSL.std.450 `Fma`
    /// is not used: Vulkan lets it round twice. A `Bf16` kernel declines, as does an integer one.
    pub(crate) fn fma(
        &mut self,
        ty: Word,
        a: Word,
        b: Word,
        c: Word,
    ) -> Result<Spelling, LowerError> {
        if !matches!(
            self.dtype,
            ElementKind::F16 | ElementKind::F32 | ElementKind::F64
        ) {
            return Ok(Spelling::Declined(Decline::UnsupportedDtypeForOp {
                op: DeclinedOp::Fma,
                dtype: self.dtype,
                why: "OpFmaKHR is lowered for F16, F32 and F64 kernels only".to_string(),
            }));
        }
        Ok(sp(lo(self.b.fma_khr(ty, None, a, b, c))?))
    }

    /// `Pack`, `Extract`, `Add`, `Sub`, `Mul`, `Min` or `Max` on an `OpTypeVector` of `lanes` compute-dtype lanes.
    pub(crate) fn vector(
        &mut self,
        op: VectorOp,
        lanes: u8,
        args: &[Word],
    ) -> Result<Spelling, LowerError> {
        let t = self.t;
        let v = self.b.type_vector(t, u32::from(lanes));
        let (min, max) = (int_minmax(self.fam, false), int_minmax(self.fam, true));
        let float = matches!(
            self.dtype,
            ElementKind::F16 | ElementKind::F32 | ElementKind::F64
        );
        let id = match (op, args) {
            (VectorOp::Pack, _) => self.b.composite_construct(v, None, args.iter().copied()),
            (VectorOp::Extract(i), &[x]) => self.b.composite_extract(t, None, x, [u32::from(i)]),
            (VectorOp::Add, &[a, b]) if float => self.b.f_add(v, None, a, b),
            (VectorOp::Add, &[a, b]) => self.b.i_add(v, None, a, b),
            (VectorOp::Sub, &[a, b]) if float => self.b.f_sub(v, None, a, b),
            (VectorOp::Sub, &[a, b]) => self.b.i_sub(v, None, a, b),
            (VectorOp::Mul, &[a, b]) if float => self.b.f_mul(v, None, a, b),
            (VectorOp::Mul, &[a, b]) => self.b.i_mul(v, None, a, b),
            (VectorOp::Min | VectorOp::Max, &[a, b]) if float => {
                let bl = self.b.type_vector(self.boolean, u32::from(lanes));
                Ok(nan_minmax_on(
                    &mut self.b,
                    v,
                    bl,
                    op == VectorOp::Max,
                    a,
                    b,
                )?)
            }
            (VectorOp::Min, &[a, b]) => Ok(self.gl_on(v, min, &[a, b])?),
            (VectorOp::Fma, &[a, b, c]) => return self.fma(v, a, b, c),
            (VectorOp::Max, &[a, b]) => Ok(self.gl_on(v, max, &[a, b])?),
            _ => {
                return Ok(Spelling::Declined(Decline::UnsupportedOp {
                    op: DeclinedOp::Kernel,
                    why: format!("vector {op:?} is not lowered by the spirv backend"),
                }));
            }
        };
        Ok(Spelling::Spelled(lo(id)?.to_string()))
    }
}

/// NaN-propagating max/min, A on ties, over a result type `t` and its boolean type `bl` (scalar or vector).
fn nan_minmax_on(
    b_: &mut Builder,
    t: Word,
    bl: Word,
    is_max: bool,
    a: Word,
    b: Word,
) -> Result<Word, LowerError> {
    let na = lo(b_.is_nan(bl, None, a))?;
    let nb = lo(b_.is_nan(bl, None, b))?;
    let cmp = if is_max {
        lo(b_.f_ord_greater_than_equal(bl, None, a, b))?
    } else {
        lo(b_.f_ord_less_than_equal(bl, None, a, b))?
    };
    let pick = lo(b_.select(t, None, cmp, a, b))?;
    let with_b = lo(b_.select(t, None, nb, b, pick))?;
    lo(b_.select(t, None, na, a, with_b))
}

/// The GLSL.std.450 integer min or max of the dtype's signedness.
fn int_minmax(fam: Family, max: bool) -> GLOp {
    match (max, fam.is_signed()) {
        (false, false) => GLOp::UMin,
        (false, true) => GLOp::SMin,
        (true, false) => GLOp::UMax,
        (true, true) => GLOp::SMax,
    }
}

/// The float operators: `unary` and the float arms of `binary` and `arith`.
pub(crate) struct FloatOps<'e> {
    pub(crate) em: &'e mut Em,
}

impl FloatOps<'_> {
    /// `cond ? 1.0 : 0.0` in the compute dtype.
    fn flag(&mut self, cond: Word) -> Result<Word, LowerError> {
        let (one, zero) = (self.em.fconst(1.0), self.em.fconst(0.0));
        lo(self.em.b.select(self.em.t, None, cond, one, zero))
    }

    fn neg(&mut self, x: Word) -> Result<Word, LowerError> {
        lo(self.em.b.f_negate(self.em.t, None, x))
    }

    fn sqr(&mut self, x: Word) -> Result<Word, LowerError> {
        let r = lo(self.em.b.f_mul(self.em.t, None, x, x))?;
        self.em.round_if_bf16(r)
    }

    fn recip(&mut self, x: Word) -> Result<Word, LowerError> {
        let one = self.em.fconst(1.0);
        lo(self.em.b.f_div(self.em.t, None, one, x))
    }

    fn sigmoid(&mut self, x: Word) -> Result<Word, LowerError> {
        let nx = self.neg(x)?;
        let e = self.em.gl(GLOp::Exp, &[nx])?;
        let one = self.em.fconst(1.0);
        let d = lo(self.em.b.f_add(self.em.t, None, one, e))?;
        lo(self.em.b.f_div(self.em.t, None, one, d))
    }

    fn silu(&mut self, x: Word) -> Result<Word, LowerError> {
        let s = self.sigmoid(x)?;
        lo(self.em.b.f_mul(self.em.t, None, x, s))
    }

    fn expm1(&mut self, x: Word) -> Result<Word, LowerError> {
        let e = self.em.gl(GLOp::Exp, &[x])?;
        let one = self.em.fconst(1.0);
        lo(self.em.b.f_sub(self.em.t, None, e, one))
    }

    /// `ln(x) * (1/ln(10))`.
    fn log10(&mut self, x: Word) -> Result<Word, LowerError> {
        let l = self.em.gl(GLOp::Log, &[x])?;
        let k = self.em.fconst(std::f64::consts::LOG10_E);
        lo(self.em.b.f_mul(self.em.t, None, l, k))
    }

    fn log1p(&mut self, x: Word) -> Result<Word, LowerError> {
        let one = self.em.fconst(1.0);
        let s = lo(self.em.b.f_add(self.em.t, None, one, x))?;
        self.em.gl(GLOp::Log, &[s])
    }

    /// `x > 0 ? 1 : 0`.
    fn step(&mut self, x: Word) -> Result<Word, LowerError> {
        let (zero, one) = (self.em.fconst(0.0), self.em.fconst(1.0));
        let gt = lo(self.em.b.f_ord_greater_than(self.em.boolean, None, x, zero))?;
        lo(self.em.b.select(self.em.t, None, gt, one, zero))
    }

    /// `x > 0 ? 1 : (x < 0 ? -1 : 0)`; NaN gives 0, as the Slang speller's compare chain does.
    fn sign(&mut self, x: Word) -> Result<Word, LowerError> {
        let (zero, one, mone) = (
            self.em.fconst(0.0),
            self.em.fconst(1.0),
            self.em.fconst(-1.0),
        );
        let gt = lo(self.em.b.f_ord_greater_than(self.em.boolean, None, x, zero))?;
        let lt = lo(self.em.b.f_ord_less_than(self.em.boolean, None, x, zero))?;
        let neg = lo(self.em.b.select(self.em.t, None, lt, mone, zero))?;
        lo(self.em.b.select(self.em.t, None, gt, one, neg))
    }

    /// `x < 0 ? 0 : x`: NaN-propagating, since `x < 0` is false for NaN.
    fn relu(&mut self, x: Word) -> Result<Word, LowerError> {
        let zero = self.em.fconst(0.0);
        let lt = lo(self.em.b.f_ord_less_than(self.em.boolean, None, x, zero))?;
        lo(self.em.b.select(self.em.t, None, lt, zero, x))
    }

    /// The ops built from plain arithmetic and selects; valid at every float width.
    fn unary_arith(&mut self, op: UnaryOp, x: Word) -> Result<Option<Word>, LowerError> {
        let r = match op {
            UnaryOp::Neg => self.neg(x),
            UnaryOp::Sqr => self.sqr(x),
            UnaryOp::Recip => self.recip(x),
            UnaryOp::Relu => self.relu(x),
            UnaryOp::Sign => self.sign(x),
            UnaryOp::Step => self.step(x),
            _ => return Ok(None),
        };
        r.map(Some)
    }

    /// Everything defined at 64 bits: the one-call table plus the arithmetic ops.
    fn unary_wide(&mut self, op: UnaryOp, x: Word) -> Result<Option<Word>, LowerError> {
        match lookup(GL_UNARY_WIDE, &op) {
            Some(g) => self.em.gl(g, &[x]).map(Some),
            None => self.unary_arith(op, x),
        }
    }

    /// Transcendentals composed of other ops (32-bit only).
    fn unary_composite(&mut self, op: UnaryOp, x: Word) -> Result<Option<Word>, LowerError> {
        let r = match op {
            UnaryOp::Sigmoid => self.sigmoid(x),
            UnaryOp::Silu => self.silu(x),
            UnaryOp::Expm1 => self.expm1(x),
            UnaryOp::Log10 => self.log10(x),
            UnaryOp::Log1p => self.log1p(x),
            _ => return Ok(None),
        };
        r.map(Some)
    }

    /// The transcendental ops: 32-bit only (GLSL.std.450 does not define them at 64 bits).
    fn unary_narrow(&mut self, op: UnaryOp, x: Word) -> Result<Option<Word>, LowerError> {
        match lookup(GL_UNARY_NARROW, &op) {
            Some(g) => self.em.gl(g, &[x]).map(Some),
            None => self.unary_composite(op, x),
        }
    }

    /// `Popc`, `Clz` or `Brev` of a 32-bit integer scalar of the compute type, or `None` for anything else: a
    /// vector, another width (the operand's own type is read, so a narrow value cannot pass) or another op.
    fn int_bits(&mut self, op: UnaryOp, x: Word) -> Result<Option<Word>, LowerError> {
        let t = self.em.t;
        if !matches!(self.em.fam, Family::I32 | Family::U32) || type_of(&self.em.b, x) != Some(t) {
            return Ok(None);
        }
        let r = match op {
            UnaryOp::Popc => lo(self.em.b.bit_count(t, None, x))?,
            UnaryOp::Brev => lo(self.em.b.bit_reverse(t, None, x))?,
            UnaryOp::Clz => {
                // `FindUMsb` reads the pattern and gives all ones for zero, so `31 - it` wraps to 32.
                let msb = self.em.gl(GLOp::FindUMsb, &[x])?;
                let top = self.em.b.constant_bit32(t, 31);
                lo(self.em.b.i_sub(t, None, top, msb))?
            }
            _ => return Ok(None),
        };
        Ok(Some(r))
    }

    pub(crate) fn unary(&mut self, op: UnaryOp, x: Word) -> Result<Spelling, LowerError> {
        if let Some(r) = self.int_bits(op, x)? {
            return Ok(sp(r));
        }
        if !self.em.fam.is_float() {
            return Ok(decline_unary(
                op,
                self.em.dtype,
                "v1 unary is float/double; integer dtypes have no unary math",
            ));
        }
        if let Some(why) = self
            .em
            .strict
            .then(|| unary_refusal(op, self.em.fam))
            .flatten()
        {
            return Ok(decline_unary(op, self.em.dtype, &why));
        }
        if POLYFILL_UNARY.contains(&op) {
            return Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Unary(op),
                why: "declined with the Slang emitter's set: erf/erfc/gelu/lgamma/cbrt/asinh/acosh/atanh need polyfills".to_string(),
            }));
        }
        if let Some(r) = self.unary_wide(op, x)? {
            return Ok(sp(r));
        }
        if self.em.fam == Family::F64 {
            return Ok(decline_unary(
                op,
                self.em.dtype,
                "GLSL.std.450 does not define this function at 64 bits",
            ));
        }
        match self.unary_narrow(op, x)? {
            Some(r) => Ok(sp(r)),
            None => Ok(decline_unary(op, self.em.dtype, "no SPIR-V spelling")),
        }
    }

    /// NaN-propagating max/min, A on ties (`>=`/`<=`): the KISS-Ops `max_prop`/`min_prop`
    /// decomposition, in the order the Slang speller uses.
    fn nan_minmax(&mut self, is_max: bool, a: Word, b: Word) -> Result<Word, LowerError> {
        let (t, bl) = (self.em.t, self.em.boolean);
        nan_minmax_on(&mut self.em.b, t, bl, is_max, a, b)
    }

    /// Floored remainder (torch.remainder, sign-of-divisor), not fmod.
    fn rem_floored(&mut self, a: Word, b: Word) -> Result<Word, LowerError> {
        let t = self.em.t;
        let q = lo(self.em.b.f_div(t, None, a, b))?;
        let f = self.em.gl(GLOp::Floor, &[q])?;
        let m = lo(self.em.b.f_mul(t, None, f, b))?;
        lo(self.em.b.f_sub(t, None, a, m))
    }

    /// The six comparisons, as `1.0` / `0.0` in the compute dtype. `!=` is unordered (NaN is
    /// unequal to everything), the rest ordered, matching C's operators.
    fn compare(&mut self, op: BinaryOp, a: Word, b: Word) -> Result<Option<Word>, LowerError> {
        let bl = self.em.boolean;
        let cond = match op {
            BinaryOp::CmpEq => self.em.b.f_ord_equal(bl, None, a, b),
            BinaryOp::CmpNe => self.em.b.f_unord_not_equal(bl, None, a, b),
            BinaryOp::CmpLt => self.em.b.f_ord_less_than(bl, None, a, b),
            BinaryOp::CmpLe => self.em.b.f_ord_less_than_equal(bl, None, a, b),
            BinaryOp::CmpGt => self.em.b.f_ord_greater_than(bl, None, a, b),
            BinaryOp::CmpGe => self.em.b.f_ord_greater_than_equal(bl, None, a, b),
            _ => return Ok(None),
        };
        self.flag(lo(cond)?).map(Some)
    }

    /// The value for a float binary op, or `None` when the op has no spelling at this width.
    fn binary_fp_value(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Result<Option<Word>, LowerError> {
        if let Some(g) = lookup(GL_BINARY_WIDE, &op) {
            return self.em.gl(g, &[a, b]).map(Some);
        }
        if self.em.fam == Family::F32 {
            if let Some(g) = lookup(GL_BINARY_NARROW, &op) {
                return self.em.gl(g, &[a, b]).map(Some);
            }
        }
        match op {
            BinaryOp::Max | BinaryOp::Min => self.nan_minmax(op == BinaryOp::Max, a, b).map(Some),
            BinaryOp::Rem => self.rem_floored(a, b).map(Some),
            BinaryOp::RemTrunc => lo(self.em.b.f_rem(self.em.t, None, a, b)).map(Some),
            _ => self.compare(op, a, b),
        }
    }

    pub(crate) fn binary_fp(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Result<Spelling, LowerError> {
        if let Some(why) = self.em.strict.then(|| binary_refusal(op)).flatten() {
            return Ok(decline_binary(op, self.em.dtype, &why));
        }
        if let Some(r) = self.binary_fp_value(op, a, b)? {
            return Ok(sp(r));
        }
        Ok(match op {
            BinaryOp::Pow | BinaryOp::Atan2 => decline_binary(
                op,
                self.em.dtype,
                "GLSL.std.450 does not define this function at 64 bits",
            ),
            BinaryOp::Copysign | BinaryOp::Nextafter => {
                Spelling::Declined(Decline::UnsupportedOp {
                    op: DeclinedOp::Binary(op),
                    why: "declined by design with the Slang emitter's set".to_string(),
                })
            }
            _ => decline_binary(op, self.em.dtype, "no float lowering for this op"),
        })
    }

    pub(crate) fn arith_float(
        &mut self,
        op: ArithOp,
        a: Word,
        b: Word,
    ) -> Result<Option<Word>, LowerError> {
        if self.em.strict && arith_refusal(op).is_some() {
            return Ok(None);
        }
        let t = self.em.t;
        let r = match op {
            ArithOp::Add => self.em.b.f_add(t, None, a, b),
            ArithOp::Sub => self.em.b.f_sub(t, None, a, b),
            ArithOp::Mul => self.em.b.f_mul(t, None, a, b),
            ArithOp::Div => self.em.b.f_div(t, None, a, b),
            _ => return Ok(None),
        };
        let r = lo(r)?;
        self.em.round_if_bf16(r).map(Some)
    }
}

/// The integer arms of `binary` and `arith`.
struct IntOps<'e> {
    em: &'e mut Em,
}

impl IntOps<'_> {
    /// The shift count as Unpopped defines it (`docs/int-div-shift-semantics.md`, rule 3): its
    /// bits read as unsigned, modulo the width `N`, i.e. `count & (N - 1)`. SPIR-V makes a count
    /// `>= N` poison (3.3.14), so the mask is not optional; it also defines a negative count.
    fn shift_count(&mut self, count: Word) -> Result<Word, LowerError> {
        let mask = self.em.iconst(i64::from(self.em.fam.bits() - 1));
        lo(self.em.b.bitwise_and(self.em.t, None, count, mask))
    }

    /// `<<` discards the bits shifted out and is defined for any `a`, signed or not.
    fn shift_left(&mut self, a: Word, b: Word) -> Result<Word, LowerError> {
        let count = self.shift_count(b)?;
        lo(self.em.b.shift_left_logical(self.em.t, None, a, count))
    }

    /// `>>` follows the signedness of the dtype: arithmetic on `i32`, logical on `u32`.
    fn shift_right(&mut self, a: Word, b: Word) -> Result<Word, LowerError> {
        let count = self.shift_count(b)?;
        let r = if self.em.fam.is_signed() {
            self.em.b.shift_right_arithmetic(self.em.t, None, a, count)
        } else {
            self.em.b.shift_right_logical(self.em.t, None, a, count)
        };
        lo(r)
    }

    fn int_value(&mut self, op: BinaryOp, a: Word, b: Word) -> Result<Option<Word>, LowerError> {
        let t = self.em.t;
        let r = match op {
            BinaryOp::BitAnd => lo(self.em.b.bitwise_and(t, None, a, b)),
            BinaryOp::BitOr => lo(self.em.b.bitwise_or(t, None, a, b)),
            BinaryOp::BitXor => lo(self.em.b.bitwise_xor(t, None, a, b)),
            BinaryOp::Shl => self.shift_left(a, b),
            BinaryOp::Shr => self.shift_right(a, b),
            BinaryOp::Min | BinaryOp::Max if self.em.fam.bits() == 32 => {
                let g = int_minmax(self.em.fam, op == BinaryOp::Max);
                self.em.gl(g, &[a, b])
            }
            _ => return self.int_compare(op, a, b),
        };
        r.map(Some)
    }

    pub(crate) fn binary_int(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Result<Spelling, LowerError> {
        Ok(match self.int_value(op, a, b)? {
            Some(r) => sp(r),
            None => decline_binary(
                op,
                self.em.dtype,
                "no integer lowering for this op; the logical ops are the Bool surface",
            ),
        })
    }

    /// `cond ? 1 : 0` in the integer compute dtype (the integer twin of [`FloatOps`] flag).
    fn int_flag(&mut self, cond: Word) -> Result<Word, LowerError> {
        let (one, zero) = (self.em.iconst(1), self.em.iconst(0));
        lo(self.em.b.select(self.em.t, None, cond, one, zero))
    }

    /// The six comparisons at `I32` (signed) or `U32` (unsigned), as `1` / `0`.
    fn int_compare(&mut self, op: BinaryOp, a: Word, b: Word) -> Result<Option<Word>, LowerError> {
        let bl = self.em.boolean;
        let ordered = if self.em.fam.is_signed() {
            self.signed_order(op, a, b)
        } else {
            self.unsigned_order(op, a, b)
        };
        let cond = match op {
            BinaryOp::CmpEq => self.em.b.i_equal(bl, None, a, b),
            BinaryOp::CmpNe => self.em.b.i_not_equal(bl, None, a, b),
            _ => match ordered {
                Some(c) => c,
                None => return Ok(None),
            },
        };
        self.int_flag(lo(cond)?).map(Some)
    }

    /// `<`, `<=`, `>`, `>=` on signed operands; `None` for any other op.
    fn signed_order(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Option<Result<Word, rspirv::dr::Error>> {
        let bl = self.em.boolean;
        Some(match op {
            BinaryOp::CmpLt => self.em.b.s_less_than(bl, None, a, b),
            BinaryOp::CmpLe => self.em.b.s_less_than_equal(bl, None, a, b),
            BinaryOp::CmpGt => self.em.b.s_greater_than(bl, None, a, b),
            BinaryOp::CmpGe => self.em.b.s_greater_than_equal(bl, None, a, b),
            _ => return None,
        })
    }

    /// `<`, `<=`, `>`, `>=` on unsigned operands; `None` for any other op.
    fn unsigned_order(
        &mut self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Option<Result<Word, rspirv::dr::Error>> {
        let bl = self.em.boolean;
        Some(match op {
            BinaryOp::CmpLt => self.em.b.u_less_than(bl, None, a, b),
            BinaryOp::CmpLe => self.em.b.u_less_than_equal(bl, None, a, b),
            BinaryOp::CmpGt => self.em.b.u_greater_than(bl, None, a, b),
            BinaryOp::CmpGe => self.em.b.u_greater_than_equal(bl, None, a, b),
            _ => return None,
        })
    }

    /// `b == 0`, or (signed) also `a == MIN && b == -1`: the divisions the total rule redefines.
    fn div_is_special(&mut self, a: Word, b: Word) -> Result<Word, LowerError> {
        let bl = self.em.boolean;
        let zero = self.em.iconst(0);
        let by_zero = lo(self.em.b.i_equal(bl, None, b, zero))?;
        if !self.em.fam.is_signed() {
            return Ok(by_zero);
        }
        let min = self.em.iconst(if self.em.fam.is_wide() {
            i64::MIN
        } else {
            i64::from(i32::MIN)
        });
        let neg1 = self.em.iconst(-1);
        let a_min = lo(self.em.b.i_equal(bl, None, a, min))?;
        let b_neg1 = lo(self.em.b.i_equal(bl, None, b, neg1))?;
        let overflow = lo(self.em.b.logical_and(bl, None, a_min, b_neg1))?;
        lo(self.em.b.logical_or(bl, None, by_zero, overflow))
    }

    /// Integer `a / b` by the total rule (`docs/int-div-shift-semantics.md` rules 1 and 2): a zero
    /// divisor gives `a`, and so does `MIN / -1` (signed), the wrapping answer. SPIR-V leaves both
    /// undefined but does not trap (3.3.13), so an unconditional select is allowed, unlike C: the
    /// divisor is replaced by `1` when it is one of those cases, and `a / 1 == a`.
    fn int_div(&mut self, a: Word, b: Word) -> Result<Word, LowerError> {
        let t = self.em.t;
        let bad = self.div_is_special(a, b)?;
        let one = self.em.iconst(1);
        let safe = lo(self.em.b.select(t, None, bad, one, b))?;
        if self.em.fam.is_signed() {
            lo(self.em.b.s_div(t, None, a, safe))
        } else {
            lo(self.em.b.u_div(t, None, a, safe))
        }
    }

    /// Integer division is total (rules 1 and 2, see [`Self::int_div`]); the plan gate admits it
    /// only for a backend that declares `total_integer_ops`, and this one does. The
    /// other arithmetic wraps.
    pub(crate) fn arith_int(
        &mut self,
        op: ArithOp,
        a: Word,
        b: Word,
    ) -> Result<Option<Word>, LowerError> {
        let t = self.em.t;
        let r = match op {
            ArithOp::Add => self.em.b.i_add(t, None, a, b),
            ArithOp::Sub => self.em.b.i_sub(t, None, a, b),
            ArithOp::Mul => self.em.b.i_mul(t, None, a, b),
            ArithOp::Div => return self.int_div(a, b).map(Some),
            _ => return Ok(None),
        };
        lo(r).map(Some)
    }
}
