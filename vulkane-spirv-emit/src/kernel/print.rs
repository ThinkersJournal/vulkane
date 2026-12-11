// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Print` as a `NonSemantic.DebugPrintf` instruction.
//!
//! The device needs `VK_KHR_shader_non_semantic_info` (core in Vulkan 1.3). The instruction is non-semantic: the text
//! appears only while the Khronos validation layer's debug printf is enabled, and nothing is written otherwise.

use rspirv::dr::Operand;
use unpopped::backend::LowerError;
use unpopped::kernel::PrintPart;

use super::{Kc, refuse};
use crate::ops::lo;

/// The name of the instruction set, and the number of its one instruction.
const PRINTF_IMPORT: &str = "NonSemantic.DebugPrintf";
const DEBUG_PRINTF: u32 = 1;

impl Kc<'_> {
    pub(super) fn print(&self, parts: &[PrintPart]) -> Result<(), LowerError> {
        let print = vulkane_kernel_text::print_format(self.kernel, parts)
            .map_err(|why| refuse(self.kernel, why))?;
        let mut values = Vec::with_capacity(print.values.len());
        for (value, _) in &print.values {
            values.push(Operand::IdRef(self.expr(value)?));
        }
        let mut e = self.em.borrow_mut();
        let imported = e.b.module_ref().ext_inst_imports.iter().find_map(|i| {
            matches!(i.operands.first(), Some(Operand::LiteralString(s)) if s == PRINTF_IMPORT)
                .then_some(i.result_id)
                .flatten()
        });
        let import = if let Some(id) = imported {
            id
        } else {
            e.b.extension("SPV_KHR_non_semantic_info");
            e.b.ext_inst_import(PRINTF_IMPORT)
        };
        let format = e.b.string(print.format);
        let void = e.b.type_void();
        let operands = std::iter::once(Operand::IdRef(format)).chain(values);
        lo(e.b.ext_inst(void, None, import, DEBUG_PRINTF, operands)).map(drop)
    }
}
