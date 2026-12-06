// SPDX-License-Identifier: MIT OR Apache-2.0
//! The GLSL functions that convert between `float` and the OCP FP8 formats, with integer operations on the bit
//! patterns, step for step as `vulkane-spirv-emit` (`fp8.rs`) does and as `unpopped`'s `cast_ref.rs` defines the
//! result: nearest even; an overflow is the format's NaN (`E4M3FN`) or infinity (`E5M2`), or with `clamp` its largest
//! finite value; a NaN is the quiet NaN of its sign.

use std::fmt::Write;

use unpopped_vocab::ElementKind;
use vulkane_kernel_text::Layout;

/// The name prefix of `elem`'s functions.
pub(crate) fn prefix(elem: ElementKind) -> Option<&'static str> {
    match elem {
        ElementKind::Fp8E4M3FN => Some("fp8e4"),
        ElementKind::Fp8E5M2 => Some("fp8e5"),
        _ => None,
    }
}

struct Format {
    mant: u32,
    bias: u32,
    max_finite: u32,
    overflow: u32,
    nan: u32,
}

/// The decode and encode functions of one format.
fn functions(name: &str, f: &Format, infinity: bool) -> String {
    let Format {
        mant,
        bias,
        max_finite,
        overflow,
        nan,
    } = *f;
    let shift = 23 - mant;
    let rebias = (127 - bias) << 23;
    let unit = (127 + 1 - bias - mant) << 23;
    let first = 1u32 << mant;
    let half = (1u32 << (shift - 1)) - 1;
    let code_bias = (127 - bias) << mant;
    let base = 151 - bias - mant;
    let first_normal = (128 - bias) << 23;
    let inf = if infinity {
        format!("    r = m == {overflow}u ? 0x7f800000u : r;\n")
    } else {
        String::new()
    };
    let mut s = String::new();
    let _ = write!(
        s,
        "float {name}_dec(uint8_t c)\n{{\n    uint u = uint(c);\n    uint m = u & 0x7fu;\n    uint r = m < {first}u ? floatBitsToUint(float(m) * uintBitsToFloat({unit}u)) : (m << {shift}) + {rebias}u;\n    r = m > {max_finite}u ? 0x7fc00000u : r;\n{inf}    return uintBitsToFloat(r | ((u & 0x80u) << 24));\n}}\n"
    );
    let _ = write!(
        s,
        "uint8_t {name}_enc(float x, bool clamped)\n{{\n    uint bits = floatBitsToUint(x);\n    uint a = bits & 0x7fffffffu;\n    uint code;\n    if (a < {first_normal}u) {{\n        uint n = min({base}u - (a >> 23), 25u);\n        uint sig = (a & 0x7fffffu) | 0x800000u;\n        code = (sig + ((1u << (n - 1u)) - 1u) + ((sig >> n) & 1u)) >> n;\n    }} else {{\n        code = ((a + {half}u + ((a >> {shift}) & 1u)) >> {shift}) - {code_bias}u;\n    }}\n    code = code > {max_finite}u ? (clamped ? {max_finite}u : {overflow}u) : code;\n    code = a > 0x7f800000u ? {nan}u : code;\n    return uint8_t(code | ((bits >> 24) & 0x80u));\n}}\n"
    );
    s
}

/// The functions of each format `layout` holds.
pub(crate) fn helpers(layout: &Layout) -> String {
    let holds = |t: ElementKind| {
        layout
            .buffers
            .iter()
            .map(|b| b.elem)
            .chain(layout.local_elems.iter().copied())
            .any(|e| e == t)
    };
    let mut s = String::new();
    if holds(ElementKind::Fp8E4M3FN) {
        let f = Format {
            mant: 3,
            bias: 7,
            max_finite: 0x7e,
            overflow: 0x7f,
            nan: 0x7f,
        };
        s.push_str(&functions("fp8e4", &f, false));
    }
    if holds(ElementKind::Fp8E5M2) {
        let f = Format {
            mant: 2,
            bias: 15,
            max_finite: 0x7b,
            overflow: 0x7c,
            nan: 0x7e,
        };
        s.push_str(&functions("fp8e5", &f, true));
    }
    s
}
