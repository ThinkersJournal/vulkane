// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Print` as the language's device print.

use unpopped::backend::LowerError;
use unpopped::kernel::PrintPart;
use unpopped_vocab::ElementKind::F32;

use super::W;
use crate::print::{print_format, print_literal};

impl W<'_> {
    pub(super) fn print(&mut self, parts: &[PrintPart]) -> Result<(), LowerError> {
        if self.d.print("", &[]).is_none() {
            return Err(self.no("`Print` is not lowered: this language has no device print"));
        }
        let print = print_format(self.kernel, parts).map_err(|why| self.no(why))?;
        let Some(literal) = print_literal(&print.format) else {
            return Err(self.no(
                "a `Print` text with a character other than printable ASCII and the newline is not lowered",
            ));
        };
        let mut args = Vec::with_capacity(print.values.len());
        for (value, elem) in print.values {
            let x = self.expr(value)?;
            args.push(if elem == F32 {
                self.pinned_elem(x, F32)?
            } else {
                x
            });
        }
        let line = self
            .d
            .print(&literal, &args)
            .expect("the dialect prints, as asked above");
        self.emit(&line)
    }
}
