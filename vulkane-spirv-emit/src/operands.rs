// SPDX-License-Identifier: MIT OR Apache-2.0
//! The operand types a float operator takes. `check_kernel` admits an operator over values of a type other than the
//! compute dtype (`F16`, `F64`, FP8 in an `F32` kernel), and its instruction here is typed at the compute dtype, so
//! such an operand is declined rather than written into a module no validator accepts. A comparison takes any one
//! float type. Integer kernels are not looked at: their operators go through the integer seam.

use rspirv::dr::Builder;
use rspirv::spirv::{Op, Word};
use unpopped::backend::{Decline, DeclinedOp, Spelling};
use unpopped::ir::BinaryOp;

use crate::ids::type_of;
use crate::ops::Em;

fn is_float_type(b: &Builder, ty: Word) -> bool {
    b.module_ref()
        .types_global_values
        .iter()
        .any(|i| i.result_id == Some(ty) && i.class.opcode == Op::TypeFloat)
}

/// The operand check made before an operator is spelled.
pub(crate) struct Operands<'e> {
    pub(crate) em: &'e Em,
}

impl Operands<'_> {
    fn refusal(&self) -> Spelling {
        Spelling::Declined(Decline::UnsupportedDtypeForOp {
            op: DeclinedOp::Kernel,
            dtype: self.em.dtype,
            why: format!(
                "an operator in a {:?} kernel takes {:?} operands: a value of another type is reached through a Cast",
                self.em.dtype, self.em.dtype
            ),
        })
    }

    /// The decline for a float operator whose operands are not all of the compute type.
    pub(crate) fn refuse_operands(&self, ids: &[Word]) -> Option<Spelling> {
        let fits = !self.em.fam.is_float()
            || ids
                .iter()
                .all(|&i| type_of(&self.em.b, i) == Some(self.em.t));
        (!fits).then(|| self.refusal())
    }

    /// [`Operands::refuse_operands`] for a binary operator: a comparison takes two values of any one float type.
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
        if !comparison || !self.em.fam.is_float() {
            return self.refuse_operands(&[a, b]);
        }
        let module = &self.em.b;
        let ty = type_of(module, a);
        let fits = ty == type_of(module, b) && ty.is_some_and(|t| is_float_type(module, t));
        (!fits).then(|| self.refusal())
    }
}
