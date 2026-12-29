// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Let`, `Assign`, `Load`, `Store` and their masked forms.

use super::*;

/// `Let`, `Assign`, `Load`, `Store` and their masked forms.
pub(super) struct Data<'w, 'a> {
    pub(super) w: &'w mut W<'a>,
}

impl Data<'_, '_> {
    pub(super) fn data(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init: v } | Stmt::Assign { local, value: v } => {
                let v = self.w.expr(v)?;
                self.w.emit(&format!("l{local} = {v};"))
            }
            Stmt::Load { local, place } => {
                let mut at = Places { w: self.w };
                if let Some((name, index, elem, writable)) = at.packed(place)? {
                    let Some(e) = self.w.d.packed_load(&name, &index, elem, writable) else {
                        return Err(self
                            .w
                            .no(format!("a packed {elem:?} load has no spelling here")));
                    };
                    return self.w.emit(&format!("l{local} = {e};"));
                }
                let (e, pun) = at.accessed(place)?;
                let mut e = at.read_of(place, e)?;
                if let Some((stored, value)) = pun {
                    e = at.w.punned(&e, stored, value)?;
                }
                if let Some(elem) = at.buffer_elem(place) {
                    e = self.w.d.buffer_read(elem, e);
                }
                self.w.emit(&format!("l{local} = {e};"))
            }
            Stmt::Store { place, value } => {
                if let Some((name, index, elem, _)) = (Places { w: self.w }).packed(place)? {
                    let v = self.w.expr(value)?;
                    let Some(lines) = self.w.d.packed_store(&name, &index, elem, &v) else {
                        return Err(self
                            .w
                            .no(format!("a packed {elem:?} store has no spelling here")));
                    };
                    return lines.iter().try_for_each(|l| self.w.emit(l));
                }
                let (e, pun) = Places { w: self.w }.accessed(place)?;
                let v = self.w.expr(value)?;
                let mut v = match pun {
                    // A float is pinned before its bits are taken, so its multiplies and adds are not fused.
                    Some((stored, value @ ElementKind::F32)) => {
                        let v = self.w.pinned_elem(v, value)?;
                        self.w.punned(&v, value, stored)?
                    }
                    Some((stored, value)) => self.w.punned(&v, value, stored)?,
                    None => self.w.pinned(v, place)?,
                };
                if let Some(elem) = (Places { w: self.w }).buffer_elem(place) {
                    v = self.w.d.buffer_write(elem, v);
                }
                let text = Places { w: self.w }.write_of(place, &e, &v)?;
                self.w.emit(&text)
            }
            _ => unreachable!("`stmt` routes only data statements here"),
        }
    }

    /// Predicated access (ROADMAP 9e): a guarded plain access, so the memory is not touched where the mask is false
    /// (no bounds check, no race record: exactly the IR's meaning). `MaskedLoad` is
    /// `if (mask) { l = element; } else { l = fill; }`, `MaskedStore` is `if (mask) { element = value; }`; each goes
    /// through the plain `Load` / `Store` path, so an atomically typed buffer and a pinned float value behave as there.
    pub(super) fn masked(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => {
                let t = self.w.condition(mask)?;
                self.w.line(&format!("if {t} {{"));
                self.guarded(&Stmt::Load {
                    local: *local,
                    place: place.clone(),
                })?;
                self.w.line("} else {");
                self.guarded(&Stmt::Assign {
                    local: *local,
                    value: fill.clone(),
                })?;
                self.w.emit("}")
            }
            Stmt::MaskedStore { place, value, mask } => {
                let t = self.w.condition(mask)?;
                self.w.line(&format!("if {t} {{"));
                self.guarded(&Stmt::Store {
                    place: place.clone(),
                    value: value.clone(),
                })?;
                self.w.emit("}")
            }
            _ => unreachable!("`stmt` routes only masked statements here"),
        }
    }

    /// One data statement one level deeper (the depth is restored on an error too).
    fn guarded(&mut self, s: &Stmt) -> Result<(), LowerError> {
        self.w.depth += 1;
        let r = self.data(s);
        self.w.depth -= 1;
        r
    }
}
