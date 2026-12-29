// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Let`, `Assign`, `Load`, `Store` and their masked forms.

use super::*;

/// `Let`, `Assign`, `Load`, `Store` and their masked forms.
pub(super) struct Data<'a, 'k> {
    pub(super) kc: &'a Kc<'k>,
}

impl Data<'_, '_> {
    /// `Let`, `Assign`, `Load` and `Store`.
    pub(super) fn data(&self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init: value } | Stmt::Assign { local, value } => {
                self.assign(*local, value)
            }
            Stmt::Load { local, place } => Memory { kc: self.kc }.load_stmt(*local, place),
            Stmt::Store { place, value } => Memory { kc: self.kc }.store_stmt(place, value),
            _ => unreachable!("`stmt` routes only data statements here"),
        }
    }

    /// Predicated access (ROADMAP 9e) as the structured `If` it means: the access sits in the taken arm only, so the
    /// memory is not touched where the mask is false (no bounds check, no race record). A `OpSelect` of a load would
    /// still execute it.
    pub(super) fn masked(&self, s: &Stmt) -> Result<(), LowerError> {
        let (mask, then, els) = match s {
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => (
                mask,
                Block(vec![Stmt::Load {
                    local: *local,
                    place: place.clone(),
                }]),
                Block(vec![Stmt::Assign {
                    local: *local,
                    value: fill.clone(),
                }]),
            ),
            Stmt::MaskedStore { place, value, mask } => (
                mask,
                Block(vec![Stmt::Store {
                    place: place.clone(),
                    value: value.clone(),
                }]),
                Block(vec![]),
            ),
            _ => unreachable!("`stmt` routes only masked statements here"),
        };
        Flow { kc: self.kc }.lower_if(mask, &then, &els)
    }

    pub(super) fn assign(&self, local: u32, value: &ScalarExpr) -> Result<(), LowerError> {
        let v = self.kc.expr(value)?;
        self.kc.store_local(local, v)
    }
}
