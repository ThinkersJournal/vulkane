// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Place::Raw` and `Place::AllocRaw` (ROADMAP row 8h): a byte offset into a buffer or a shared/private array, lowered
//! as the element index `byte_offset >> log2(size)`.
//!
//! This slice takes an access of the base's own element type. A type pun, a raw access in a viewed kernel and a raw
//! atomic are declined. A misaligned or out-of-range
//! offset traps in the IR; here, as for an out-of-range element index, nothing checks it.

use rspirv::spirv::{StorageClass, Word};
use unpopped::backend::LowerError;
use unpopped::exec::MemorySpace;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{ParamKind, Place};
use unpopped_vocab::ElementKind;

use super::{Memory, refuse};
use crate::operands::type_of;
use crate::ops::lo;

/// log2 of the size of the element types a raw access is lowered for.
fn shift_of(elem: ElementKind) -> Option<u32> {
    use ElementKind::{F32, F64, I8, I16, I32, I64, U8, U16, U32, U64};
    match elem {
        I8 | U8 => Some(0),
        I16 | U16 => Some(1),
        I32 | U32 | F32 => Some(2),
        I64 | U64 | F64 => Some(3),
        _ => None,
    }
}

impl Memory<'_, '_> {
    /// `Some((pointer, element type))` when `place` is byte-addressed.
    pub(super) fn raw(&self, place: &Place) -> Result<Option<(Word, Word)>, LowerError> {
        match place {
            Place::Raw {
                buffer,
                byte_offset,
                elem,
            } => {
                let slot = usize::try_from(*buffer).expect("buffer id fits usize");
                let ParamKind::Buffer { elem: base, .. } = self.kc.kernel.params[slot].kind else {
                    return Err(refuse(self.kc.kernel, "a Raw place over a non-buffer"));
                };
                if self.kc.params.is_some() {
                    return Err(refuse(
                        self.kc.kernel,
                        "a Raw place in a viewed kernel is not lowered",
                    ));
                }
                let stored = self.kc.buf_elem[slot];
                let idx = self.raw_index("Raw", byte_offset, base, *elem)?;
                let zero = self.kc.u32_const(0);
                let mut e = self.kc.em.borrow_mut();
                let ptr_t = e.b.type_pointer(None, StorageClass::StorageBuffer, stored);
                let ptr =
                    lo(e.b.access_chain(ptr_t, None, self.kc.bufs[slot], [zero, idx]))?;
                Ok(Some((ptr, stored)))
            }
            Place::AllocRaw {
                alloc,
                byte_offset,
                elem,
            } => {
                let slot = usize::try_from(*alloc).expect("alloc id fits usize");
                let decl = &self.kc.kernel.allocs[slot];
                let class = match decl.space {
                    MemorySpace::Private => StorageClass::Private,
                    _ => StorageClass::Workgroup,
                };
                let stored = self.kc.t();
                let idx = self.raw_index("AllocRaw", byte_offset, decl.elem, *elem)?;
                let mut e = self.kc.em.borrow_mut();
                let ptr_t = e.b.type_pointer(None, class, stored);
                let ptr = lo(e.b.access_chain(ptr_t, None, self.kc.allocs[slot], [idx]))?;
                Ok(Some((ptr, stored)))
            }
            _ => Ok(None),
        }
    }

    /// The element index of `byte_offset`.
    fn raw_index(
        &self,
        name: &str,
        byte_offset: &ScalarExpr,
        base: ElementKind,
        elem: ElementKind,
    ) -> Result<Word, LowerError> {
        let Some(shift) = shift_of(elem).filter(|_| base == elem) else {
            return Err(refuse(
                self.kc.kernel,
                format!("a {name} place reading {elem:?} out of {base:?} storage is not lowered"),
            ));
        };
        let mut idx = self.kc.expr(byte_offset)?;
        if shift > 0 {
            let by = self.kc.u32_const(shift);
            let mut e = self.kc.em.borrow_mut();
            let Some(ty) = type_of(&e.b, idx) else {
                return Err(refuse(
                    self.kc.kernel,
                    format!("a {name} offset of no known type"),
                ));
            };
            idx = lo(e.b.shift_right_logical(ty, None, idx, by))?;
        }
        Ok(idx)
    }
}
