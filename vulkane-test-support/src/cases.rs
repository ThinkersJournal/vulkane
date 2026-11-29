// SPDX-License-Identifier: MIT OR Apache-2.0
//! The cases the behaviour oracle runs, how closely a device must match the host for each, and
//! which input rows an op is specified on. Shared by both tests in `oracle_live.rs`.

use unpopped::ir::{BinaryOp, Expr, OpDef, UnaryOp, input, konst};
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, StructureKey, structure_key};

/// How closely the device must match the host for one op.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Tol {
    /// Bit-identical (NaN equals NaN).
    Exact,
    /// Bit-identical except that `+0` and `-0` are the same: SPIR-V does not specify the sign of a
    /// zero result (`OpFRem`, `sign`, IEEE `maxNum`/`minNum` ties), and a host keeps its own.
    ZeroSign,
    /// `|got - want| <= rel * |want| + abs`, for functions whose accuracy Vulkan only bounds.
    Close { rel: f32, abs: f32 },
    /// No accuracy bound is asserted: a differing cell is counted and reported, never failed (`f64` `OpFRem`/`OpFMod`, whose
    /// result differs by device and by op at `f64`; the `f32` oracle compares them exactly).
    Unbounded,
}

const CLOSE: Tol = Tol::Close {
    rel: 1e-5,
    abs: 1e-5,
};
/// Vulkan bounds `sin`/`cos` by an absolute error of 2^-11 on [-pi, pi] and says nothing tighter.
const TRIG: Tol = Tol::Close {
    rel: 1e-4,
    abs: 5e-4,
};

fn within(g: f32, w: f32, rel: f32, abs: f32) -> bool {
    if g.is_infinite() || w.is_infinite() {
        return g == w;
    }
    (g - w).abs() <= rel * w.abs() + abs
}

fn agree_f32(tol: Tol, g: f32, w: f32) -> bool {
    if g.is_nan() && w.is_nan() {
        return true;
    }
    match tol {
        Tol::Exact => false,
        Tol::ZeroSign => g == 0.0 && w == 0.0,
        Tol::Close { rel, abs } => within(g, w, rel, abs),
        Tol::Unbounded => false,
    }
}

/// Do the two result cells agree under `tol`? Non-float cells must be bit-identical.
pub fn agree(tol: Tol, dt: ElementKind, got: u32, want: u32) -> bool {
    got == want
        || (dt == ElementKind::F32 && agree_f32(tol, f32::from_bits(got), f32::from_bits(want)))
}

/// Which input rows the op is specified on. Outside it SPIR-V leaves the result undefined (or, for
/// a signed-zero input, device-dependent), so a disagreement there is reported, not failed.
#[derive(Copy, Clone, Debug)]
pub enum Domain {
    /// Every row.
    All,
    /// GLSL.std.450 `Pow`: undefined for `x < 0` and for `x == 0 && y <= 0`.
    Pow,
    /// GLSL.std.450 `Atan2`: undefined for `x == 0 && y == 0`; a `-0` `y` is also excluded, because
    /// whether a device keeps the sign of a zero input is not something SPIR-V promises.
    Atan2,
}

impl Domain {
    /// Whether the input row lies where the function is defined.
    pub fn holds(self, row: &[u32]) -> bool {
        let f = |i: usize| f32::from_bits(row[i]);
        match self {
            Domain::All => true,
            Domain::Pow => f(0) > 0.0,
            Domain::Atan2 => !(f(0) == 0.0 && f(1) == 0.0) && row[0] != (-0.0f32).to_bits(),
        }
    }
}

impl Domain {
    /// [`Domain::holds`] for `f64` rows (the `f64` cases' inputs, decoded).
    #[must_use]
    pub fn holds_f64(self, row: &[f64]) -> bool {
        match self {
            Domain::All => true,
            Domain::Pow => row[0] > 0.0,
            Domain::Atan2 => {
                !(row[0] == 0.0 && row[1] == 0.0) && row[0].to_bits() != (-0.0f64).to_bits()
            }
        }
    }
}

/// One op at one dtype, with the input columns it is run on.
pub struct Case {
    pub domain: Domain,
    pub name: String,
    pub dt: ElementKind,
    pub tol: Tol,
    pub def: OpDef,
    pub key: StructureKey,
    pub inputs: Vec<Vec<u32>>,
}

fn key(n_operands: usize, cat: OpCategory, dt: ElementKind) -> StructureKey {
    // A small `align` defeats vectorization, so the plan is `Schedule::Scalar` for every backend.
    let a = OperandDesc::new(1, &[1 << 20], &[1], dt, 4);
    structure_key(cat, &vec![a; n_operands], ArchSku::Sm89)
}

const F32_VALUES: [f32; 13] = [
    -3.5, -2.5, -1.0, -0.5, -0.0, 0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 3.5, 10.0,
];
const INT_VALUES: [u32; 9] = [
    0,
    1,
    0xFFFF_FFFF,
    0x8000_0000,
    0x7FFF_FFFF,
    0x1234_5678,
    0xDEAD_BEEF,
    0x0000_FFFF,
    7,
];

fn f32_bits() -> Vec<u32> {
    F32_VALUES.iter().map(|v| v.to_bits()).collect()
}

/// All ordered pairs of `values` as two parallel columns.
fn pairs(values: &[u32]) -> Vec<Vec<u32>> {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for &x in values {
        for &y in values {
            a.push(x);
            b.push(y);
        }
    }
    vec![a, b]
}

fn unary_tol(op: UnaryOp) -> Tol {
    use UnaryOp::*;
    match op {
        Neg | Abs | Floor | Ceil | Trunc | Round | Step => Tol::Exact,
        // `sign(+-0)` is 0, and which zero a device returns is not specified (Lavapipe: `-0`). `relu(-0)` is `max(-0, 0)`, an IEEE
        // `maxNum` tie of two zeros: the NVIDIA GeForce RTX 4070 (621.40) returns `+0` where the host keeps `-0`, found when
        // `VULKANE_DEVICE_NAME` first ran this oracle on that adapter (the Radeon, the first compute device, returns `-0`).
        Sign | Relu => Tol::ZeroSign,
        // Vulkan gives these no tight accuracy bound; Lavapipe's `asin`/`acos` are a few 1e-5 off.
        Sin | Cos | Tan | Asin | Acos => TRIG,
        _ => CLOSE,
    }
}

fn binary_tol(op: BinaryOp) -> Tol {
    use BinaryOp::*;
    match op {
        Max | Min | CmpEq | CmpNe | CmpLt | CmpLe | CmpGt | CmpGe | Rem => Tol::Exact,
        // IEEE `maxNum`/`minNum` of `+0` and `-0` may return either zero.
        RemTrunc | FmaxIeee | FminIeee => Tol::ZeroSign,
        _ => CLOSE,
    }
}

const F32_UNARY: [UnaryOp; 31] = [
    UnaryOp::Neg,
    UnaryOp::Abs,
    UnaryOp::Sqr,
    UnaryOp::Sqrt,
    UnaryOp::Rsqrt,
    UnaryOp::Recip,
    UnaryOp::Exp,
    UnaryOp::Log,
    UnaryOp::Tanh,
    UnaryOp::Sigmoid,
    UnaryOp::Relu,
    UnaryOp::Silu,
    UnaryOp::Sin,
    UnaryOp::Cos,
    UnaryOp::Floor,
    UnaryOp::Ceil,
    UnaryOp::Round,
    UnaryOp::Sign,
    UnaryOp::Step,
    UnaryOp::Trunc,
    UnaryOp::Exp2,
    UnaryOp::Log2,
    UnaryOp::Expm1,
    UnaryOp::Log10,
    UnaryOp::Log1p,
    UnaryOp::Sinh,
    UnaryOp::Cosh,
    UnaryOp::Tan,
    UnaryOp::Asin,
    UnaryOp::Acos,
    UnaryOp::Atan,
];

const F32_BINARY: [BinaryOp; 14] = [
    BinaryOp::Max,
    BinaryOp::Min,
    BinaryOp::Pow,
    BinaryOp::Rem,
    BinaryOp::RemTrunc,
    BinaryOp::Atan2,
    BinaryOp::FmaxIeee,
    BinaryOp::FminIeee,
    BinaryOp::CmpEq,
    BinaryOp::CmpNe,
    BinaryOp::CmpLt,
    BinaryOp::CmpLe,
    BinaryOp::CmpGt,
    BinaryOp::CmpGe,
];

fn unary_cases() -> impl Iterator<Item = Case> {
    let f = ElementKind::F32;
    F32_UNARY.into_iter().map(move |op| {
        let name = format!("u_{op:?}_f32").to_lowercase();
        Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 1, &[f], input(0).unary(op)),
            name,
            dt: f,
            tol: unary_tol(op),
            key: key(2, OpCategory::UnaryElementwise, f),
            inputs: vec![f32_bits()],
        }
    })
}

fn binary_cases() -> impl Iterator<Item = Case> {
    let f = ElementKind::F32;
    F32_BINARY.into_iter().map(move |op| {
        let name = format!("b_{op:?}_f32").to_lowercase();
        let domain = match op {
            BinaryOp::Pow => Domain::Pow,
            BinaryOp::Atan2 => Domain::Atan2,
            _ => Domain::All,
        };
        Case {
            domain,
            def: OpDef::elementwise(&name, 2, &[f], input(0).binary(op, input(1))),
            name,
            dt: f,
            tol: binary_tol(op),
            key: key(3, OpCategory::BinaryElementwise, f),
            inputs: pairs(&f32_bits()),
        }
    })
}

type Build = fn() -> Expr;

fn arith_cases() -> impl Iterator<Item = Case> {
    let f = ElementKind::F32;
    let arith: [(&str, Build); 4] = [
        ("add", || input(0) + input(1)),
        ("sub", || input(0) - input(1)),
        ("mul", || input(0) * input(1)),
        ("div", || input(0) / input(1)),
    ];
    arith.into_iter().map(move |(tag, build)| {
        let name = format!("a_{tag}_f32");
        Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 2, &[f], build()),
            name,
            dt: f,
            tol: if tag == "div" { CLOSE } else { Tol::Exact },
            key: key(3, OpCategory::BinaryElementwise, f),
            inputs: pairs(&f32_bits()),
        }
    })
}

fn int_cases() -> impl Iterator<Item = Case> {
    [ElementKind::I32, ElementKind::U32]
        .into_iter()
        .flat_map(|dt| {
            let tag = if dt == ElementKind::I32 { "i32" } else { "u32" };
            let bit_ops = [
                BinaryOp::BitAnd,
                BinaryOp::BitOr,
                BinaryOp::BitXor,
                BinaryOp::Shl,
                BinaryOp::Shr,
            ];
            let mut v: Vec<Case> = bit_ops
                .into_iter()
                .map(|op| {
                    let name = format!("b_{op:?}_{tag}").to_lowercase();
                    int_case(
                        name.clone(),
                        dt,
                        OpDef::elementwise(&name, 2, &[dt], input(0).binary(op, input(1))),
                    )
                })
                .collect();
            let name = format!("a_mixed_{tag}");
            let body = input(0) * input(1) + input(0) - input(1);
            v.push(int_case(
                name.clone(),
                dt,
                OpDef::elementwise(&name, 2, &[dt], body),
            ));
            v
        })
}

fn int_case(name: String, dt: ElementKind, def: OpDef) -> Case {
    Case {
        domain: Domain::All,
        name,
        dt,
        tol: Tol::Exact,
        def,
        key: key(3, OpCategory::BinaryElementwise, dt),
        inputs: pairs(&INT_VALUES),
    }
}

/// Every case the oracle runs: f32 unary and binary ops, f32 arithmetic, i32/u32 integer ops.
pub fn cases() -> Vec<Case> {
    unary_cases()
        .chain(binary_cases())
        .chain(arith_cases())
        .chain(int_cases())
        .collect()
}

// ---- f64 (ROADMAP row 3f) ------------------------------------------------------------------------------------------------------------
// An `f64` element is two device words, low then high, so an `f64` case's columns hold `2 * rows` words and its results do too.

/// Values chosen to tell a real double from an `f32` that was widened: `1 + 2^-52`, `0.1` and `pi` do not survive a round trip
/// through `f32`, and `1.0e200` does not fit one. No subnormals: whether a device flushes them is a float-controls question this
/// oracle does not ask.
const F64_SAMPLES: [f64; 15] = [
    -3.5,
    -2.5,
    -0.0,
    0.0,
    0.25,
    1.0,
    1.5,
    10.0,
    1.000_000_000_000_000_2,
    0.1,
    std::f64::consts::PI,
    -std::f64::consts::E,
    1.0e200,
    -1.0e200,
    1.0e-200,
];

/// The words of `values`, low then high.
fn f64_words(vals: &[f64]) -> Vec<u32> {
    vals.iter()
        .flat_map(|v| {
            let b = v.to_bits();
            [b as u32, (b >> 32) as u32]
        })
        .collect()
}

/// All ordered pairs of `F64_SAMPLES` as two parallel word columns.
fn f64_pairs() -> Vec<Vec<u32>> {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for &x in &F64_SAMPLES {
        for &y in &F64_SAMPLES {
            a.push(x);
            b.push(y);
        }
    }
    vec![f64_words(&a), f64_words(&b)]
}

/// Do two `f64` results agree under `tol`? (`Close` takes its `rel` as a relative bound and ignores `abs`: no `f64` case here has
/// a zero reference with a nonzero result.)
#[must_use]
pub fn agree_f64(tol: Tol, got: u64, want: u64) -> bool {
    if got == want {
        return true;
    }
    let (g, w) = (f64::from_bits(got), f64::from_bits(want));
    if g.is_nan() && w.is_nan() {
        return true;
    }
    match tol {
        Tol::Exact => false,
        Tol::ZeroSign => g == 0.0 && w == 0.0,
        Tol::Unbounded => false,
        Tol::Close { rel, .. } => {
            if g.is_infinite() || w.is_infinite() {
                return g == w;
            }
            (g - w).abs() <= f64::from(rel) * w.abs()
        }
    }
}

/// `f64` correctly-rounded or exact ops compare bit for bit; the ones Vulkan only bounds get a relative tolerance far below any
/// difference between two `f64` implementations and far above a last-place difference.
const F64_CLOSE: Tol = Tol::Close {
    rel: 1e-14,
    abs: 0.0,
};
/// Transcendentals at `f64`: 1e-12 relative separates a real double implementation from the `f32` one (about 1e-7).
const F64_TRANSCENDENTAL: Tol = Tol::Close {
    rel: 1e-12,
    abs: 0.0,
};

fn f64_unary_tol(op: UnaryOp) -> Tol {
    use UnaryOp::*;
    match op {
        Neg | Abs | Sqr | Floor | Ceil | Trunc | Round | Relu | Step => Tol::Exact,
        Sign => Tol::ZeroSign,
        Sqrt | Recip | Rsqrt => F64_CLOSE,
        _ => F64_TRANSCENDENTAL,
    }
}

fn f64_binary_tol(op: BinaryOp) -> Tol {
    use BinaryOp::*;
    match op {
        Max | Min | CmpEq | CmpNe | CmpLt | CmpLe | CmpGt | CmpGe => Tol::Exact,
        Rem | RemTrunc => Tol::Unbounded,
        FmaxIeee | FminIeee => Tol::ZeroSign,
        _ => F64_TRANSCENDENTAL,
    }
}

/// Every `f64` case: each unary and binary op the `f32` oracle runs (the op lists, `F32_UNARY` and `F32_BINARY`), `Asinh`, `Acosh`,
/// `Atanh` and `Cbrt`, five constants-in-the-body cases and the four arithmetic operators, at `f64`. **No case is dropped here for being declined**: an emitter that does not lower an op at `f64` declines it
/// (`try_generate` returns `Err`) and the device test reports it as declined, so the list is the whole family the oracle could cover,
/// and what each emitter accepts is read off the emitter. Needs a device with `shaderFloat64` and a host C compiler.
#[must_use]
pub fn f64_cases() -> Vec<Case> {
    let f = ElementKind::F64;
    let mut out = Vec::new();
    for op in F32_UNARY {
        let name = format!("u_{op:?}_f64").to_lowercase();
        out.push(Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 1, &[f], input(0).unary(op)),
            name,
            dt: f,
            tol: f64_unary_tol(op),
            key: key(2, OpCategory::UnaryElementwise, f),
            inputs: vec![f64_words(&F64_SAMPLES)],
        });
    }
    // The unary ops the `f32` list does not carry that an emitter can still accept at `f64` (the Slang emitter inlines the first four).
    for op in [
        UnaryOp::Asinh,
        UnaryOp::Acosh,
        UnaryOp::Atanh,
        UnaryOp::Cbrt,
    ] {
        let name = format!("u_{op:?}_f64").to_lowercase();
        out.push(Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 1, &[f], input(0).unary(op)),
            name,
            dt: f,
            tol: F64_TRANSCENDENTAL,
            key: key(2, OpCategory::UnaryElementwise, f),
            inputs: vec![f64_words(&F64_SAMPLES)],
        });
    }
    // Constants IN THE BODY (not read from a buffer): a literal that does not survive a round trip through `f32` (`0.1`, `1.0e200`,
    // `1 + 2^-52`) tells an emitter that spells an `f64` constant with an `f32` literal from one that does not.
    let consts: [(&str, f64, Build); 5] = [
        ("mul_0p1", 0.1, || input(0) * konst(0.1)),
        ("add_large", 1.0e200, || input(0) + konst(1.0e200)),
        ("sub_one_plus_eps", 1.000_000_000_000_000_2, || {
            input(0) - konst(1.000_000_000_000_000_2)
        }),
        // A constant that is an intrinsic ARGUMENT, and one that stands alone, not the operand of an arithmetic operator.
        ("max_0p1", 0.1, || {
            input(0).binary(BinaryOp::Max, konst(0.1))
        }),
        ("alone_0p1", 0.1, || konst(0.1) + konst(0.2)),
    ];
    for (tag, _value, build) in consts {
        let name = format!("k_{tag}_f64");
        out.push(Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 1, &[f], build()),
            name,
            dt: f,
            tol: Tol::Exact,
            key: key(2, OpCategory::UnaryElementwise, f),
            inputs: vec![f64_words(&F64_SAMPLES)],
        });
    }
    for op in F32_BINARY {
        let name = format!("b_{op:?}_f64").to_lowercase();
        let domain = match op {
            BinaryOp::Pow => Domain::Pow,
            BinaryOp::Atan2 => Domain::Atan2,
            _ => Domain::All,
        };
        out.push(Case {
            domain,
            def: OpDef::elementwise(&name, 2, &[f], input(0).binary(op, input(1))),
            name,
            dt: f,
            tol: f64_binary_tol(op),
            key: key(3, OpCategory::BinaryElementwise, f),
            inputs: f64_pairs(),
        });
    }
    let arith: [(&str, Build, Tol); 4] = [
        ("add", || input(0) + input(1), Tol::Exact),
        ("sub", || input(0) - input(1), Tol::Exact),
        ("mul", || input(0) * input(1), Tol::Exact),
        ("div", || input(0) / input(1), F64_CLOSE),
    ];
    for (tag, build, tol) in arith {
        let name = format!("a_{tag}_f64");
        out.push(Case {
            domain: Domain::All,
            def: OpDef::elementwise(&name, 2, &[f], build()),
            name,
            dt: f,
            tol,
            key: key(3, OpCategory::BinaryElementwise, f),
            inputs: f64_pairs(),
        });
    }
    out
}

/// What one `f64` case found: cells compared in the op's domain, the in-domain disagreements (each a printable line), and how many
/// out-of-domain cells differ (reported only: the op is unspecified there).
pub struct F64Outcome {
    pub name: String,
    pub compared: usize,
    pub disagree: Vec<String>,
    pub undefined: usize,
    /// Cells that differ under `Tol::Unbounded`: counted, never failed.
    pub reported: usize,
}

/// Compare a device result with the host's, cell by cell (`got` and `want` are the words of the `f64` results, low then high).
#[must_use]
pub fn compare_f64(c: &Case, got: &[u32], want: &[u32]) -> F64Outcome {
    assert_eq!(got.len(), want.len(), "{}: result length", c.name);
    let mut out = F64Outcome {
        name: c.name.clone(),
        compared: 0,
        disagree: Vec::new(),
        undefined: 0,
        reported: 0,
    };
    for (j, (g, w)) in got.chunks(2).zip(want.chunks(2)).enumerate() {
        let g = u64::from(g[0]) | u64::from(g[1]) << 32;
        let w = u64::from(w[0]) | u64::from(w[1]) << 32;
        let row = f64_row(c, j);
        let in_domain = c.domain.holds_f64(&row);
        out.compared += usize::from(in_domain);
        if agree_f64(c.tol, g, w) {
            continue;
        }
        if c.tol == Tol::Unbounded {
            out.reported += 1;
        } else if in_domain {
            out.disagree.push(format!(
                "{} {row:?}: device {:e} ({g:#018x}) vs cpu-c {:e} ({w:#018x})",
                c.name,
                f64::from_bits(g),
                f64::from_bits(w)
            ));
        } else {
            out.undefined += 1;
        }
    }
    out
}

/// Decode row `j` of an `f64` case's columns.
#[must_use]
pub fn f64_row(c: &Case, j: usize) -> Vec<f64> {
    c.inputs
        .iter()
        .map(|col| f64::from_bits(u64::from(col[2 * j]) | u64::from(col[2 * j + 1]) << 32))
        .collect()
}

#[cfg(test)]
mod f64_agree_tests {
    use super::*;

    const ONE: u64 = 0x3FF0_0000_0000_0000;

    /// `agree_f64` is not vacuous: it separates what each tolerance must separate, and the case table is what the device test needs.
    #[test]
    fn agree_f64_separates_what_each_tolerance_must() {
        assert!(agree_f64(Tol::Exact, ONE, ONE));
        assert!(
            !agree_f64(Tol::Exact, ONE, ONE + 1),
            "Exact: one ulp apart is a disagreement"
        );
        assert!(
            agree_f64(Tol::Exact, f64::NAN.to_bits(), (-f64::NAN).to_bits()),
            "NaN equals NaN"
        );
        assert!(
            agree_f64(Tol::ZeroSign, 0, 1 << 63),
            "+0 and -0 agree under ZeroSign"
        );
        assert!(!agree_f64(Tol::ZeroSign, ONE, ONE + 1));
        assert!(
            agree_f64(F64_CLOSE, ONE, ONE + 1),
            "Close: one ulp is within 1e-14"
        );
        assert!(
            !agree_f64(F64_CLOSE, ONE, (1.0 + 1e-9_f64).to_bits()),
            "Close: 1e-9 off is a disagreement"
        );
        assert!(!agree_f64(F64_CLOSE, f64::INFINITY.to_bits(), ONE));
    }

    /// Every `f64` case has whole elements (an even word count per column), equal columns, and covers unary and binary ops.
    #[test]
    fn the_f64_cases_are_well_formed() {
        let cases = f64_cases();
        assert_eq!(cases.len(), 31 + 4 + 5 + 14 + 4);
        for c in &cases {
            assert_eq!(c.dt, ElementKind::F64);
            let n = c.inputs[0].len();
            assert!(
                n % 2 == 0 && n >= 2 * F64_SAMPLES.len(),
                "{}: {n} words",
                c.name
            );
            assert!(
                c.inputs.iter().all(|col| col.len() == n),
                "{}: columns differ",
                c.name
            );
        }
        assert!(
            cases.iter().any(|c| c.inputs.len() == 1) && cases.iter().any(|c| c.inputs.len() == 2)
        );
    }
}
