// SPDX-License-Identifier: MIT OR Apache-2.0
//! Atomics for `Backend::lower_kernel` (ROADMAP row 8d): `AtomicRmw` and
//! `AtomicCas` on a storage-buffer element or a workgroup-array element.
//!
//! `AtomicOp` maps to `OpAtomic{IAdd,SMin,UMin,SMax,UMax,And,Or,Xor,Exchange}` (the signed or
//! unsigned form follows the compute dtype) and `AtomicCas` to `OpAtomicCompareExchange`, whose
//! result is the value found either way, as in the IR. A 64-bit integer kernel with an atomic declares
//! `Int64Atomics`. In an `F32`/`F64` kernel an `Add` is `OpAtomicFAddEXT` (capability
//! `AtomicFloat32AddEXT`/`AtomicFloat64AddEXT`) and an `Exchange` the core `OpAtomicExchange`; the host
//! enables `VK_EXT_shader_atomic_float` and the matching feature. `F16` is declined. Scope maps `Subgroup`, `Block` and `Device`
//! to the SPIR-V scopes of the same name; anything wider is a decline. `Relaxed` carries no
//! ordering bits; `Acquire`, `Release` and `AcqRel`/`SeqCst` (collapsed to `AcquireRelease`, as the
//! fence does) add the memory class of the pointer. A `Private` array is no atomic target in SPIR-V
//! and is declined.

use std::cell::Cell;

use rspirv::spirv::{Capability, MemorySemantics, Scope as SpvScope, Word};
use unpopped::backend::LowerError;
use unpopped::exec::{MemorySpace, Scope};
use unpopped::kernel::{AtomicOp, MemoryOrder, Place, Stmt};

use super::{Kc, Memory, refuse};
use crate::family::Family;
use crate::ops::lo;

/// The atomic capabilities already declared.
#[derive(Default)]
pub(super) struct Declared {
    /// `Int64Atomics` (a 64-bit atomic was lowered).
    wide: Cell<bool>,
    /// The float-atomic-add capability.
    float: Cell<bool>,
}

/// `AtomicRmw` and `AtomicCas`.
pub(super) struct Atomics<'a, 'k> {
    pub(super) kc: &'a Kc<'k>,
}

impl Atomics<'_, '_> {
    /// The SPIR-V scope of an atomic's IR scope, or a decline.
    fn atomic_scope(&self, scope: Scope) -> Result<SpvScope, LowerError> {
        match scope {
            Scope::Subgroup => Ok(SpvScope::Subgroup),
            Scope::Block => Ok(SpvScope::Workgroup),
            Scope::Device => Ok(SpvScope::Device),
            other => Err(refuse(
                self.kc.kernel,
                format!("an atomic at scope {other:?} is not lowered"),
            )),
        }
    }

    /// The memory-semantics bits of `order` for the memory `place` lives in.
    fn atomic_semantics(&self, place: &Place, order: MemoryOrder) -> Result<u32, LowerError> {
        let class = match place {
            Place::Alloc { alloc, .. } => {
                let slot = usize::try_from(*alloc).expect("alloc id fits usize");
                match self.kc.kernel.allocs[slot].space {
                    MemorySpace::Shared => MemorySemantics::WORKGROUP_MEMORY,
                    other => {
                        return Err(refuse(
                            self.kc.kernel,
                            format!("an atomic on a {other:?} array is not lowered"),
                        ));
                    }
                }
            }
            _ => MemorySemantics::UNIFORM_MEMORY,
        };
        let ord = match order {
            MemoryOrder::Relaxed => return Ok(MemorySemantics::empty().bits()),
            MemoryOrder::Acquire => MemorySemantics::ACQUIRE,
            MemoryOrder::Release => MemorySemantics::RELEASE,
            MemoryOrder::AcqRel | MemoryOrder::SeqCst => MemorySemantics::ACQUIRE_RELEASE,
            other => {
                return Err(refuse(
                    self.kc.kernel,
                    format!("a {other:?} atomic is not lowered"),
                ));
            }
        };
        Ok((ord | class).bits())
    }

    /// One atomic read-modify-write or compare-exchange statement.
    pub(super) fn atomic(&self, s: &Stmt) -> Result<(), LowerError> {
        if self.kc.em.borrow().fam == Family::Bf16 {
            return Err(refuse(self.kc.kernel, "a Bf16 atomic is not lowered"));
        }
        if self.kc.em.borrow().fam.is_half() {
            return Err(refuse(
                self.kc.kernel,
                "an F16 atomic needs shaderBufferFloat16AtomicAdd, not lowered: it has no device to verify on",
            ));
        }
        let float_add = matches!(
            s,
            Stmt::AtomicRmw {
                op: AtomicOp::Add,
                ..
            }
        ) && self.kc.em.borrow().fam.is_float();
        if float_add && !self.kc.declared.float.replace(true) {
            // Declared once, and only for a kernel that has a float atomic add (an exchange needs neither).
            let mut e = self.kc.em.borrow_mut();
            let cap = if e.fam == Family::F64 {
                Capability::AtomicFloat64AddEXT
            } else {
                Capability::AtomicFloat32AddEXT
            };
            e.b.capability(cap);
            e.b.extension("SPV_EXT_shader_atomic_float_add");
        }
        if self.kc.em.borrow().fam.is_wide() && !self.kc.declared.wide.replace(true) {
            // Declared once, and only for a kernel that has a 64-bit atomic.
            self.kc
                .em
                .borrow_mut()
                .b
                .capability(Capability::Int64Atomics);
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
                let found = self.atomic_rmw(*op, place, value, *order, *scope)?;
                old.map_or(Ok(()), |l| self.kc.store_local(l, found))
            }
            Stmt::AtomicCas {
                place,
                expected,
                desired,
                old,
                order,
                scope,
            } => {
                let found = self.atomic_cas(place, expected, desired, *order, *scope)?;
                old.map_or(Ok(()), |l| self.kc.store_local(l, found))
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
                let found =
                    self.atomic_cas_weak(place, expected, desired, *order, *failure, *scope)?;
                if let Some(l) = old {
                    self.kc.store_local(*l, found.0)?;
                }
                self.kc.store_local(*stored, found.1)
            }
            _ => unreachable!("`stmt` routes only atomics here"),
        }
    }

    fn atomic_rmw(
        &self,
        op: AtomicOp,
        place: &Place,
        value: &unpopped::ir::ScalarExpr,
        order: MemoryOrder,
        scope: Scope,
    ) -> Result<Word, LowerError> {
        if self.kc.em.borrow().fam.is_float() && !matches!(op, AtomicOp::Add | AtomicOp::Exchange) {
            // Refused: not lowered.
            return Err(refuse(
                self.kc.kernel,
                format!("a float atomic {op:?} is not lowered (ROADMAP row 8d)"),
            ));
        }
        let spv = self.atomic_scope(scope)?;
        let sem = self.atomic_semantics(place, order)?;
        let ptr = Memory { kc: self.kc }.pointer(place)?;
        let v = self.kc.expr(value)?;
        let signed = self.kc.em.borrow().fam.is_signed();
        let float = self.kc.em.borrow().fam.is_float();
        let (t, sc, sm) = (
            self.kc.t(),
            self.kc.u32_const(spv as u32),
            self.kc.u32_const(sem),
        );
        let mut e = self.kc.em.borrow_mut();
        let b = &mut e.b;
        lo(match (op, signed) {
            (AtomicOp::Add, _) if float => b.atomic_f_add_ext(t, None, ptr, sc, sm, v),
            (AtomicOp::Add, _) => b.atomic_i_add(t, None, ptr, sc, sm, v),
            (AtomicOp::Max, true) => b.atomic_s_max(t, None, ptr, sc, sm, v),
            (AtomicOp::Max, false) => b.atomic_u_max(t, None, ptr, sc, sm, v),
            (AtomicOp::Min, true) => b.atomic_s_min(t, None, ptr, sc, sm, v),
            (AtomicOp::Min, false) => b.atomic_u_min(t, None, ptr, sc, sm, v),
            (AtomicOp::And, _) => b.atomic_and(t, None, ptr, sc, sm, v),
            (AtomicOp::Or, _) => b.atomic_or(t, None, ptr, sc, sm, v),
            (AtomicOp::Xor, _) => b.atomic_xor(t, None, ptr, sc, sm, v),
            (AtomicOp::Exchange, _) => b.atomic_exchange(t, None, ptr, sc, sm, v),
            _ => {
                drop(e);
                return Err(refuse(
                    self.kc.kernel,
                    format!("atomic op {op:?} is not lowered"),
                ));
            }
        })
    }

    /// A weak compare-exchange as the one `OpAtomicCompareExchange`: the value found, and whether `desired` was written
    /// (the value found equals `expected`, as 1 or 0). The order is the semantics operand of that one instruction; the
    /// failure order is its own operand. Neither a `SeqCst` order nor a release on the failure path is lowered.
    fn atomic_cas_weak(
        &self,
        place: &Place,
        expected: &unpopped::ir::ScalarExpr,
        desired: &unpopped::ir::ScalarExpr,
        order: MemoryOrder,
        failure: MemoryOrder,
        scope: Scope,
    ) -> Result<(Word, Word), LowerError> {
        for (what, o) in [("success", order), ("failure", failure)] {
            if o == MemoryOrder::SeqCst {
                return Err(refuse(
                    self.kc.kernel,
                    format!("a weak compare-exchange with a SeqCst {what} order is not lowered"),
                ));
            }
        }
        if !matches!(failure, MemoryOrder::Relaxed | MemoryOrder::Acquire) {
            return Err(refuse(
                self.kc.kernel,
                format!("a weak compare-exchange with a {failure:?} failure order is not lowered"),
            ));
        }
        let spv = self.atomic_scope(scope)?;
        let (sem, fail) = (
            self.atomic_semantics(place, order)?,
            self.atomic_semantics(place, failure)?,
        );
        let ptr = Memory { kc: self.kc }.pointer(place)?;
        let (cmp, new) = (self.kc.expr(expected)?, self.kc.expr(desired)?);
        let (t, sc, sm, fl) = (
            self.kc.t(),
            self.kc.u32_const(spv as u32),
            self.kc.u32_const(sem),
            self.kc.u32_const(fail),
        );
        let mut e = self.kc.em.borrow_mut();
        let found =
            lo(e.b.atomic_compare_exchange(t, None, ptr, sc, sm, fl, new, cmp))?;
        let boolean = e.boolean;
        let equal = lo(if e.fam.is_float() {
            e.b.f_ord_equal(boolean, None, found, cmp)
        } else {
            e.b.i_equal(boolean, None, found, cmp)
        })?;
        let (one, zero) = (e.iconst(1), e.iconst(0));
        let stored = lo(e.b.select(t, None, equal, one, zero))?;
        Ok((found, stored))
    }

    fn atomic_cas(
        &self,
        place: &Place,
        expected: &unpopped::ir::ScalarExpr,
        desired: &unpopped::ir::ScalarExpr,
        order: MemoryOrder,
        scope: Scope,
    ) -> Result<Word, LowerError> {
        let spv = self.atomic_scope(scope)?;
        let sem = self.atomic_semantics(place, order)?;
        let ptr = Memory { kc: self.kc }.pointer(place)?;
        let (cmp, new) = (self.kc.expr(expected)?, self.kc.expr(desired)?);
        let (t, sc, sm) = (
            self.kc.t(),
            self.kc.u32_const(spv as u32),
            self.kc.u32_const(sem),
        );
        // The failure order may not be stronger than the success order, nor a release.
        let fail = self.kc.u32_const(sem & !MemorySemantics::RELEASE.bits());
        let mut e = self.kc.em.borrow_mut();
        lo(e.b.atomic_compare_exchange(t, None, ptr, sc, sm, fail, new, cmp))
    }
}
