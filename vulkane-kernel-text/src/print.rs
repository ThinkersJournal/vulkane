// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Print` as a debug-printf format string and its operands, shared by every backend with that facility
//! (ROADMAP row 9h).

use std::fmt::Write as _;

use unpopped::ir::ScalarExpr;
use unpopped::kernel::{KernelFn, PrintPart};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

/// A `Print` ready to emit.
#[derive(Debug)]
pub struct PrintFormat<'a> {
    /// The format string: the literal text with `%` doubled, and one specifier per operand.
    pub format: String,
    /// The operands in order, each with its type.
    pub values: Vec<(&'a ScalarExpr, ElementKind)>,
}

/// The format string and operands of the `parts` of a `Print` in `kernel`.
///
/// # Errors
///
/// Why this `Print` cannot be emitted: a value that is not `I32`, `U32`, `I64`, `U64` or `F32`, or text with a NUL.
pub fn print_format<'a>(
    kernel: &KernelFn,
    parts: &'a [PrintPart],
) -> Result<PrintFormat<'a>, String> {
    let locals: Vec<Ty> = kernel.locals.iter().map(|l| l.ty()).collect();
    let mut format = String::new();
    let mut values = Vec::new();
    for part in parts {
        match part {
            PrintPart::Text(text) if text.contains('\0') => {
                return Err("a `Print` text with a NUL byte is not lowered".to_owned());
            }
            PrintPart::Text(text) => format.push_str(&text.replace('%', "%%")),
            PrintPart::Value(value) => {
                let ty = infer_ty_in(value, kernel.compute, &locals);
                let Ok(Ty::Scalar(elem)) = ty else {
                    return Err("a `Print` value whose type cannot be inferred".to_owned());
                };
                let specifier = match elem {
                    ElementKind::I32 => "%d",
                    ElementKind::U32 => "%u",
                    ElementKind::I64 => "%ld",
                    ElementKind::U64 => "%lu",
                    // Nine significant digits tell every `f32` apart.
                    ElementKind::F32 => "%.9g",
                    other => {
                        return Err(format!(
                            "a `Print` of a {other:?} value is not lowered: cast it to I32, U32, I64, U64 or F32"
                        ));
                    }
                };
                format.push_str(specifier);
                values.push((value, elem));
            }
        }
    }
    Ok(PrintFormat { format, values })
}

/// `format` as a quoted string literal of GLSL and HLSL; `None` when it has a character other than printable ASCII
/// and the newline.
#[must_use]
pub fn print_literal(format: &str) -> Option<String> {
    let mut out = String::from("\"");
    for c in format.chars() {
        match c {
            '"' | '\\' => write!(out, "\\{c}").ok()?,
            '\n' => out.push_str("\\n"),
            ' '..='~' => out.push(c),
            _ => return None,
        }
    }
    out.push('"');
    Some(out)
}
