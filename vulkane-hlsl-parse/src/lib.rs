// SPDX-License-Identifier: MIT OR Apache-2.0
//! The HLSL front end for [Unpopped](https://crates.io/crates/unpopped).
//!
//! Vulkane owns HLSL in the CireSnave ecosystem (ruling 2026-10-30), so the language's parser lives
//! here; the emitter will be `vulkane-hlsl-emit`. Unpopped keeps the language-neutral half:
//! [`Frontend`] and the `lift_*` walkers in `unpopped::convert`, which this crate feeds with a
//! grammar binding, exactly as `fishstringer-slang-parse` (formerly `vulkane-slang-parse`) does for Slang.
//!
//! * [`parse_hlsl`] - HLSL source to an error-tolerant tree-sitter CST.
//! * [`HLSL_RESIDUE`] - constructs refused as inexpressible (shared memory, barriers, atomics).
//! * [`HLSL`] - the [`Frontend`]: `numthreads` kernels with `output` / `input{K}` buffers.
//!   The buffer names are not a style choice: `out` and `in` are HLSL keywords.
//!
//! ```
//! use unpopped_convert::lift_elementwise;
//! use unpopped_vocab::ElementKind;
//! use vulkane_hlsl_parse::HLSL;
//!
//! let src = "StructuredBuffer<float> input0;\n\
//!     RWStructuredBuffer<float> output;\n\
//!     [numthreads(256, 1, 1)]\n\
//!     void copy(uint3 tid : SV_DispatchThreadID) { uint i = tid.x; output[i] = input0[i]; }";
//! let lifted = lift_elementwise(&HLSL, src, "copy", &[ElementKind::F32]).unwrap();
//! assert_eq!(lifted.n_inputs, 1);
//! ```
//!
//! The grammar crate (`tree-sitter-hlsl`) is named in exactly one place, [`parse_hlsl`].
//!
//! Known grammar residue (measured 2026-11-05, `docs/design/hlsl-parser-emitter.md` H1): the grammar
//! reports `MISSING ;` for `cbuffer N : register(bK) { .. }` and an `ERROR` for the attribute
//! `[shader("compute")]`. Both are tolerated, not patched: the lifters walk the tree for the kernel
//! function and do not require a clean parse.

use tree_sitter::{Parser, Tree};
use unpopped::ir::{BinaryOp, UnaryOp};
use unpopped_convert::Frontend;

/// Parse HLSL source into a tree-sitter CST.
///
/// `None` only if the grammar fails to load or the parser is cancelled; syntax errors
/// do not return `None`, they appear as `ERROR` nodes in the tree.
#[must_use]
pub fn parse_hlsl(src: &str) -> Option<Tree> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_hlsl::LANGUAGE_HLSL.into())
        .ok()?;
    parser.parse(src, None)
}

/// HLSL constructs that aren't IR-expressible - group-shared memory, barriers, atomics.
pub const HLSL_RESIDUE: &[&str] = &[
    "groupshared",
    "GroupMemoryBarrier",
    "DeviceMemoryBarrier",
    "AllMemoryBarrier",
    "InterlockedAdd",
    "InterlockedCompareExchange",
    "RWByteAddressBuffer",
];

/// HLSL: `numthreads` compute kernels, `output`/`input{K}` buffers.
///
/// The buffer names differ from CUDA's because `out` and `in` are **HLSL keywords** - a
/// language constraint, not a style choice.
pub const HLSL: Frontend = Frontend::new(
    "hlsl",
    "numthreads",
    HLSL_RESIDUE,
    "output",
    "input",
    parse_hlsl,
)
.with_intrinsics(hlsl_unary, hlsl_binary);

/// HLSL unary math intrinsic to [`UnaryOp`], or `None` (unrecognized, so the call is residue).
///
/// These are HLSL's own spellings (`exp`, `sqrt`, `abs`), not CUDA's `expf`. The core no longer ships a default table.
#[must_use]
pub fn hlsl_unary(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "exp" => UnaryOp::Exp,
        "log" => UnaryOp::Log,
        "sqrt" => UnaryOp::Sqrt,
        "rsqrt" => UnaryOp::Rsqrt,
        "abs" => UnaryOp::Abs,
        "tanh" => UnaryOp::Tanh,
        "sin" => UnaryOp::Sin,
        "cos" => UnaryOp::Cos,
        "floor" => UnaryOp::Floor,
        "ceil" => UnaryOp::Ceil,
        "trunc" => UnaryOp::Trunc,
        "exp2" => UnaryOp::Exp2,
        "log2" => UnaryOp::Log2,
        "log10" => UnaryOp::Log10,
        "tan" => UnaryOp::Tan,
        "asin" => UnaryOp::Asin,
        "acos" => UnaryOp::Acos,
        "atan" => UnaryOp::Atan,
        "sinh" => UnaryOp::Sinh,
        "cosh" => UnaryOp::Cosh,
        "sign" => UnaryOp::Sign,
        "rcp" => UnaryOp::Recip,
        _ => return None,
    })
}

/// HLSL binary math intrinsic to [`BinaryOp`], or `None`.
///
/// `max` and `min` are deliberately absent: HLSL does not promise which operand wins when one is NaN, and the IR
/// distinguishes the NaN-suppressing and NaN-propagating forms, so lifting them would pick a numerics behaviour the
/// source never asked for. They stay residue until a qualifier can carry the choice.
///
/// `ldexp` is absent too: HLSL allows a non-integral exponent, while [`BinaryOp::Ldexp`] requires an integer one.
#[must_use]
pub fn hlsl_binary(name: &str) -> Option<BinaryOp> {
    Some(match name {
        "pow" => BinaryOp::Pow,
        "atan2" => BinaryOp::Atan2,
        // HLSL's `fmod` takes the sign of the dividend, which is the truncated remainder, not the floored `Rem`.
        "fmod" => BinaryOp::RemTrunc,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use unpopped::LiftError;
    use unpopped::ir::{Access, ReduceOp, ScalarExpr};
    use unpopped_convert::{lift_elementwise, lift_reduction, lift_scan};
    use unpopped_vocab::ElementKind;

    const F32: &[ElementKind] = &[ElementKind::F32];

    #[test]
    fn math_tables_use_hlsl_spellings() {
        use UnaryOp as U;
        for (name, op) in [
            ("exp", U::Exp),
            ("log", U::Log),
            ("sqrt", U::Sqrt),
            ("rsqrt", U::Rsqrt),
            ("abs", U::Abs),
            ("tanh", U::Tanh),
            ("sin", U::Sin),
            ("cos", U::Cos),
            ("floor", U::Floor),
            ("ceil", U::Ceil),
            ("trunc", U::Trunc),
            ("exp2", U::Exp2),
            ("log2", U::Log2),
            ("log10", U::Log10),
            ("tan", U::Tan),
            ("asin", U::Asin),
            ("acos", U::Acos),
            ("atan", U::Atan),
            ("sinh", U::Sinh),
            ("cosh", U::Cosh),
            ("sign", U::Sign),
            ("rcp", U::Recip),
        ] {
            assert_eq!(hlsl_unary(name), Some(op), "{name}");
        }
        assert_eq!(hlsl_binary("pow"), Some(BinaryOp::Pow));
        assert_eq!(hlsl_binary("atan2"), Some(BinaryOp::Atan2));
        assert_eq!(hlsl_binary("fmod"), Some(BinaryOp::RemTrunc));
        // CUDA's spellings are not HLSL, and these three are refused on purpose (see `hlsl_binary`).
        assert_eq!(hlsl_unary("expf"), None);
        for refused in ["max", "min", "ldexp"] {
            assert_eq!(hlsl_binary(refused), None, "{refused}");
        }
    }

    /// The tables are only reached through `HLSL`'s `with_intrinsics`, so lift a real call through it.
    #[test]
    fn a_math_call_lifts_through_the_frontend() {
        let mul = include_str!("../tests/fixtures/mul.hlsl");
        let product = "input0[i] * input1[i]";
        assert_eq!(mul.matches(product).count(), 1, "fixture changed");
        let src = mul.replace(product, "exp(input0[i]) * input1[i]");
        let lifted = lift_elementwise(&HLSL, &src, "x", F32).unwrap();
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Mul(
                Box::new(ScalarExpr::Unary(
                    UnaryOp::Exp,
                    Box::new(ScalarExpr::Input(0))
                )),
                Box::new(ScalarExpr::Input(1))
            )
        );
    }

    #[test]
    fn grammar_loads_and_parses() {
        let tree = parse_hlsl("float4 f(float x) { return x; }").expect("grammar loads");
        assert!(!tree.root_node().has_error());
    }

    #[test]
    fn syntax_errors_are_error_nodes_not_none() {
        let tree = parse_hlsl("int main(").expect("a parse tree even for broken source");
        assert!(
            tree.root_node().has_error(),
            "broken source must show an ERROR node"
        );
    }

    #[test]
    fn every_residue_marker_is_refused_as_inexpressible() {
        for marker in HLSL_RESIDUE {
            let src = format!(
                "[numthreads(256,1,1)]\nvoid k(uint3 tid : SV_DispatchThreadID) {{ {marker}; output[tid.x] = input0[tid.x]; }}"
            );
            assert!(
                matches!(
                    lift_elementwise(&HLSL, &src, "x", F32),
                    Err(LiftError::Inexpressible(ref w)) if w == marker
                ),
                "{marker}: {:?}",
                lift_elementwise(&HLSL, &src, "x", F32)
            );
        }
    }

    #[test]
    fn source_without_numthreads_is_not_a_kernel() {
        assert!(matches!(
            lift_elementwise(&HLSL, "float f(float x) { return x; }", "x", F32),
            Err(LiftError::NotAKernel)
        ));
    }

    #[test]
    fn lifts_multiply_sum_and_cumsum() {
        let mul = include_str!("../tests/fixtures/mul.hlsl");
        let lifted = lift_elementwise(&HLSL, mul, "mul", F32).unwrap();
        assert_eq!(lifted.n_inputs, 2);
        assert_eq!(
            lifted.op.body,
            ScalarExpr::Mul(
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Input(1))
            )
        );
        let sum = include_str!("../tests/fixtures/rsum.hlsl");
        let lifted = lift_reduction(&HLSL, sum, "rsum", F32).unwrap();
        assert!(matches!(
            lifted.op.access,
            Access::Reduction {
                op: ReduceOp::Sum,
                ..
            }
        ));
        let cs = include_str!("../tests/fixtures/csum.hlsl");
        let lifted = lift_scan(&HLSL, cs, "csum", F32).unwrap();
        assert!(matches!(
            lifted.op.access,
            Access::Scan {
                op: ReduceOp::Sum,
                ..
            }
        ));
    }

    #[test]
    fn the_three_lifters_do_not_cross() {
        let mul = include_str!("../tests/fixtures/mul.hlsl");
        let sum = include_str!("../tests/fixtures/rsum.hlsl");
        let cs = include_str!("../tests/fixtures/csum.hlsl");
        assert!(lift_elementwise(&HLSL, sum, "x", F32).is_err());
        assert!(lift_reduction(&HLSL, mul, "x", F32).is_err());
        assert!(lift_scan(&HLSL, cs, "x", F32).is_ok());
        assert!(lift_reduction(&HLSL, cs, "x", F32).is_err());
        assert!(lift_elementwise(&HLSL, cs, "x", F32).is_err());
    }
}
