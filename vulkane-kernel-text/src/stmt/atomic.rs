// SPDX-License-Identifier: MIT OR Apache-2.0
//! Atomics (ROADMAP row 8d): `AtomicRmw` and `AtomicCas` on a buffer or shared element, spelled by
//! the dialect. A dialect with no spelling (the default) leaves a typed decline naming it, and one
//! whose atomics carry no memory order declines every non-`Relaxed` order rather than dropping it.

use unpopped::backend::LowerError;
use unpopped::kernel::{AtomicOp, MemoryOrder, Stmt};

use super::{Places, W};

/// `AtomicRmw` and `AtomicCas`.
pub(super) struct Atomics<'w, 'a> {
    pub(super) w: &'w mut W<'a>,
}

impl Atomics<'_, '_> {
    /// One atomic statement.
    pub(super) fn atomic(&mut self, s: &Stmt) -> Result<(), LowerError> {
        if self.w.sc.narrow {
            return Err(self.w.no("an atomic in a kernel holding 8- or 16-bit buffers is not lowered (the atomic target would have to be checked to be 32-bit)"));
        }
        match s {
            Stmt::AtomicRmw {
                op,
                place,
                value,
                old,
                order,
                scope,
            } => {
                self.relaxed_only(*order)?;
                self.scope_ok(*scope)?;
                if self.w.d.float() && !matches!(op, AtomicOp::Add | AtomicOp::Exchange) {
                    return Err(self.w.no(format!(
                        "a float atomic {op:?} is not lowered (ROADMAP row 8d)"
                    )));
                }
                let elem = Places { w: self.w }.element(place)?;
                let v = self.w.expr(value)?;
                let dest = old.map(|l| format!("l{l}"));
                let Some(lines) = self.w.d.atomic_rmw_lines(*op, &elem, &v, dest.as_deref()) else {
                    return Err(self.w.no(format!("atomic op {op:?} has no spelling here")));
                };
                lines.iter().try_for_each(|l| self.w.emit(l))
            }
            Stmt::AtomicCas {
                place,
                expected,
                desired,
                old,
                order,
                scope,
            } => {
                self.relaxed_only(*order)?;
                self.scope_ok(*scope)?;
                let elem = Places { w: self.w }.element(place)?;
                let (e, d) = (self.w.expr(expected)?, self.w.expr(desired)?);
                let dest = old.map(|l| format!("l{l}"));
                let Some(lines) = self.w.d.atomic_cas_lines(&elem, &e, &d, dest.as_deref()) else {
                    return Err(self.w.no("compare-exchange has no spelling here"));
                };
                lines.iter().try_for_each(|l| self.w.emit(l))
            }
            Stmt::AtomicCasWeak {
                place,
                expected,
                desired,
                old,
                stored,
                order,
                failure,
                scope,
            } => {
                self.scope_ok(*scope)?;
                let elem = Places { w: self.w }.element(place)?;
                let (e, d) = (self.w.expr(expected)?, self.w.expr(desired)?);
                let (dest, stored) = (old.map(|l| format!("l{l}")), format!("l{stored}"));
                let Some(lines) = self.w.d.atomic_cas_weak_lines(
                    &elem,
                    &e,
                    &d,
                    dest.as_deref(),
                    &stored,
                    *order,
                    *failure,
                    self.w.sc.signed,
                ) else {
                    return Err(self.w.no(format!(
                        "a weak compare-exchange with success order {order:?} and failure order {failure:?} has no spelling here"
                    )));
                };
                lines.iter().try_for_each(|l| self.w.emit(l))
            }
            _ => unreachable!("`stmt` routes only atomics here"),
        }
    }

    /// An atomic scope the dialect can spell, or a decline naming it.
    fn scope_ok(&self, scope: unpopped::exec::Scope) -> Result<(), LowerError> {
        if self.w.d.atomic_scope_ok(scope) {
            Ok(())
        } else {
            Err(self
                .w
                .no(format!("an atomic at {scope:?} scope is not lowered")))
        }
    }

    /// A dialect's atomics are relaxed; a stronger order is a decline, never a silent drop.
    fn relaxed_only(&self, order: MemoryOrder) -> Result<(), LowerError> {
        if order == MemoryOrder::Relaxed {
            Ok(())
        } else {
            Err(self.w.no(format!(
                "a {order:?} atomic is not lowered (the text atomics carry no memory order; use a Fence)"
            )))
        }
    }
}
