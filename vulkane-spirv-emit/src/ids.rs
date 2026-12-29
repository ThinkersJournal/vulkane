// SPDX-License-Identifier: MIT OR Apache-2.0
//! What the module being built already says about a result id.

use rspirv::dr::Builder;
use rspirv::spirv::{Op, Word};

/// The SPIR-V type of the value `id`.
pub(crate) fn type_of(b: &Builder, id: Word) -> Option<Word> {
    let m = b.module_ref();
    m.functions
        .iter()
        .rev()
        .flat_map(|f| f.blocks.iter().rev())
        .flat_map(|b| b.instructions.iter().rev())
        .chain(m.types_global_values.iter())
        .find(|i| i.result_id == Some(id))
        .and_then(|i| i.result_type)
}

/// Whether the value `id` is a 64-bit integer.
pub(crate) fn is_wide_value(b: &Builder, id: Word) -> bool {
    let ty = type_of(b, id);
    b.module_ref().types_global_values.iter().any(|i| {
        i.result_id == ty
            && i.class.opcode == Op::TypeInt
            && i.operands.first() == Some(&rspirv::dr::Operand::LiteralBit32(64))
    })
}
