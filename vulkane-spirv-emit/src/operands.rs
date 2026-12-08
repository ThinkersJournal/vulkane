// SPDX-License-Identifier: MIT OR Apache-2.0
//! The operand types a float operator takes. `check_kernel` admits an operator over values of a type other than the
//! compute dtype (`F16`, `F64`, FP8 in an `F32` kernel), and its instruction here is typed at the compute dtype, so
//! such an operand is declined rather than written into a module no validator accepts. A comparison takes any one
//! float type. Integer kernels are not looked at: their operators go through the integer seam.

use rspirv::spirv::{Op, Word};
use unpopped::backend::{Decline, DeclinedOp, Spelling};
use unpopped::ir::BinaryOp;

use crate::ops::Em;

impl Em {
    /// The SPIR-V type of the value `id`.
    pub(crate) fn type_of(&self, id: Word) -> Option<Word> {
        let m = self.b.module_ref();
        m.functions
            .iter()
            .rev()
            .flat_map(|f| f.blocks.iter().rev())
            .flat_map(|b| b.instructions.iter().rev())
            .chain(m.types_global_values.iter())
            .find(|i| i.result_id == Some(id))
            .and_then(|i| i.result_type)
    }

    fn is_float_type(&self, ty: Word) -> bool {
        self.b
            .module_ref()
            .types_global_values
            .iter()
            .any(|i| i.result_id == Some(ty) && i.class.opcode == Op::TypeFloat)
    }

    /// Whether the value `id` is a 64-bit integer.
    pub(crate) fn is_wide_value(&self, id: Word) -> bool {
        let ty = self.type_of(id);
        self.b.module_ref().types_global_values.iter().any(|i| {
            i.result_id == ty
                && i.class.opcode == Op::TypeInt
                && i.operands.first() == Some(&rspirv::dr::Operand::LiteralBit32(64))
        })
    }

    fn refusal(&self) -> Spelling {
        Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Kernel,
            dtype: self.dtype,
            why: format!(
                "an operator in a {:?} kernel takes {:?} operands: a value of another type is reached through a Cast",
                self.dtype, self.dtype
            ),
        })
    }

    /// The decline for a float operator whose operands are not all of the compute type.
    pub(crate) fn refuse_operands(&self, ids: &[Word]) -> Option<Spelling> {
        let fits = !self.fam.is_float() || ids.iter().all(|&i| self.type_of(i) == Some(self.t));
        (!fits).then(|| self.refusal())
    }

    /// [`Em::refuse_operands`] for a binary operator: a comparison takes two values of any one float type.
    pub(crate) fn refuse_binary_operands(
        &self,
        op: BinaryOp,
        a: Word,
        b: Word,
    ) -> Option<Spelling> {
        let comparison = matches!(
            op,
            BinaryOp::CmpEq
                | BinaryOp::CmpNe
                | BinaryOp::CmpLt
                | BinaryOp::CmpLe
                | BinaryOp::CmpGt
                | BinaryOp::CmpGe
        );
        if !comparison || !self.fam.is_float() {
            return self.refuse_operands(&[a, b]);
        }
        let ty = self.type_of(a);
        let fits = ty == self.type_of(b) && ty.is_some_and(|t| self.is_float_type(t));
        (!fits).then(|| self.refusal())
    }
}
