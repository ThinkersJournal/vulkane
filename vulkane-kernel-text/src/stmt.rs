// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statements and structured control flow.
//!
//! `If` and `While` map to the native statements; a `While` condition that needs hoisted temporaries
//! is written `while (true) { temps; if (!cond) { break; } body }` so they run every pass. `For` is a
//! native `for (init; test; update)` inside its own scope that declares the bounds once, so a
//! `continue` still runs the update. Statements after a `Break`, `Continue` or `Return` in a block
//! are dead and are not written.

use unpopped::backend::LowerError;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, CallArg, CollectiveKind, KernelFn, ParamKind, Place, Stmt,
};
use unpopped::types::{Ty, infer_ty_in};
use unpopped_vocab::ElementKind;

use crate::dialect::{Dialect, SubgroupCollective, is_narrow_int};
use crate::expr;
use crate::module;
use crate::scope::{Scope, place_name, place_ok, refuse};

mod atomic;
mod print;
mod sample;

use atomic::Atomics;

/// The text being written.
struct W<'a> {
    d: &'a dyn Dialect,
    kernel: &'a KernelFn,
    sc: &'a Scope,
    out: &'a mut String,
    depth: usize,
    loops: u32,
    pins: u32,
    /// The module's functions when a `Call` can be lowered.
    fns: Option<&'a [KernelFn]>,
    /// In a device function, the locals holding its values: the first is returned, the rest go to out-parameters.
    ret: &'a [u32],
    /// In a device function, what is bound to each parameter (see [`module::Bind`]).
    bind: &'a [Option<module::Target>],
}

/// Write the body of `kernel` at one level of indentation.
/// Whether `block` holds a `Collective` at any depth.
pub(crate) fn uses_collective(block: &Block) -> bool {
    block.0.iter().any(|s| match s {
        Stmt::Collective { .. } => true,
        Stmt::If { then, els, .. } => uses_collective(then) || uses_collective(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => uses_collective(body),
        _ => false,
    })
}

pub(crate) fn emit_body(
    d: &dyn Dialect,
    kernel: &KernelFn,
    sc: &Scope,
    fns: Option<&[KernelFn]>,
    (ret, bind): (&[u32], &[Option<module::Target>]),
    out: &mut String,
) -> Result<(), LowerError> {
    let mut w = W {
        d,
        kernel,
        sc,
        out,
        depth: 1,
        loops: 0,
        pins: 0,
        fns,
        ret,
        bind,
    };
    w.scalar_params()?;
    w.block(&kernel.body).map(drop)
}

/// The variant name of a statement: the `Debug` text up to the first non-identifier character.
fn stmt_name(s: &Stmt) -> String {
    let text = format!("{s:?}");
    text.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

impl W<'_> {
    fn line(&mut self, text: &str) {
        for _ in 0..self.depth {
            self.out.push_str("    ");
        }
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// [`Self::line`] as a statement result.
    fn emit(&mut self, text: &str) -> Result<(), LowerError> {
        self.line(text);
        Ok(())
    }

    fn no(&self, what: impl std::fmt::Display) -> LowerError {
        refuse(self.sc.backend, self.kernel, what)
    }

    /// The root spelling of `e`, its hoisted declarations written first.
    fn expr(&mut self, e: &ScalarExpr) -> Result<String, LowerError> {
        let (prelude, root) = expr::lower(self.d, self.kernel, self.sc, e)?;
        for p in prelude.iter().filter(|p| !p.is_empty()) {
            self.line(p);
        }
        Ok(root)
    }

    /// In a float kernel, `value` held in a temporary no compiler may fuse the operations of (a
    /// stored `a * b + a` must round twice, as the oracle does); otherwise `value` itself.
    fn pinned(&mut self, value: String, place: &Place) -> Result<String, LowerError> {
        if !self.sc.float {
            return Ok(value);
        }
        // The value has the element type of the place it is stored to.
        let elem = match place {
            Place::Logical { buffer, .. } => {
                match &self.kernel.params[usize::try_from(*buffer).expect("buffer id fits usize")]
                    .kind
                {
                    ParamKind::Buffer { elem, .. } => *elem,
                    _ => self.kernel.compute,
                }
            }
            _ => self.kernel.compute,
        };
        self.pinned_elem(value, elem)
    }

    /// The bits of `x`, of type `from`, as `to`.
    fn punned(&self, x: &str, from: ElementKind, to: ElementKind) -> Result<String, LowerError> {
        self.d
            .bitcast(x, from, to)
            .ok_or_else(|| self.no(format!("a type pun {from:?} -> {to:?} is not lowered")))
    }

    /// `value`, of element type `elem`, held in a temporary (see [`Self::pinned`]).
    fn pinned_elem(&mut self, value: String, elem: ElementKind) -> Result<String, LowerError> {
        let ty = self.d.type_name(elem);
        let Some(ty) = ty else {
            return Err(self.no("a float kernel needs a float type name"));
        };
        let name = format!("p{}", self.pins);
        self.pins += 1;
        let decl = self.d.temp_typed(&ty, &name, &value);
        self.line(&decl);
        Ok(name)
    }

    /// The element type of `e` in this kernel.
    fn elem_of(&self, e: &ScalarExpr) -> Result<ElementKind, LowerError> {
        let tys: Vec<Ty> = crate::scope::local_tys(self.kernel);
        match infer_ty_in(e, self.kernel.compute, &tys) {
            Ok(Ty::Scalar(t)) => Ok(t),
            _ => Err(self.no("a condition whose type cannot be inferred")),
        }
    }

    /// The boolean text of `cond != 0`. A float kernel's condition is a float (pinned first, so its
    /// multiplies and adds are not fused) or an integer leaf (a loop counter, an execution id).
    fn condition(&mut self, cond: &ScalarExpr) -> Result<String, LowerError> {
        let c = self.expr(cond)?;
        self.no_packed(cond, "condition")?;
        if !self.sc.float && !self.sc.viewed && !self.sc.index64 && !self.sc.other_sign {
            return Ok(self.d.truthy(&c, self.sc.signed));
        }
        let elem = self.elem_of(cond)?;
        if crate::dialect::is_fp8(elem) {
            return Err(self.no(format!(
                "a {elem:?} condition is not lowered: an FP8 value is reached through a Cast to F32"
            )));
        }
        let c = if matches!(elem, ElementKind::F32 | ElementKind::F64) {
            self.pinned_elem(c, elem)?
        } else {
            c
        };
        Ok(self.d.truthy_of(&c, elem))
    }

    /// A decline when `e` is an 8- or 16-bit value in a dialect that holds one in a 32-bit word
    /// ([`Dialect::packed_narrow`]) and `used` as it is.
    fn no_packed(&self, e: &ScalarExpr, used: &str) -> Result<(), LowerError> {
        if !self.d.packed_narrow() || !self.sc.narrow {
            return Ok(());
        }
        let elem = self.elem_of(e)?;
        if is_narrow_int(elem) {
            return Err(self.no(format!(
                "a {elem:?} {used} is not lowered: an 8- or 16-bit value is reached through a Cast to the compute dtype"
            )));
        }
        Ok(())
    }

    /// Lower a block; `true` when it ended in a terminator.
    fn block(&mut self, block: &Block) -> Result<bool, LowerError> {
        for s in &block.0 {
            self.stmt(s)?;
            if matches!(s, Stmt::Break | Stmt::Continue | Stmt::Return) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `body` one level deeper.
    fn nested(&mut self, body: &Block) -> Result<(), LowerError> {
        self.depth += 1;
        let r = self.block(body);
        self.depth -= 1;
        r.map(drop)
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { .. } | Stmt::Assign { .. } | Stmt::Load { .. } | Stmt::Store { .. } => self.data(s),
            Stmt::MaskedLoad { .. } | Stmt::MaskedStore { .. } => self.masked(s),
            Stmt::Barrier { .. } | Stmt::Fence { .. } => self.sync(s),
            Stmt::AtomicRmw { .. } | Stmt::AtomicCas { .. } | Stmt::AtomicCasWeak { .. } => {
                Atomics { w: self }.atomic(s)
            }
            Stmt::Collective { .. } => self.collective(s),
            // One thread's lane reorder: one assignment per result from the source lane the constant list names, as a
            // single statement. No other thread takes part and no pass rewrites it.
            Stmt::LaneShuffle {
                values,
                lanes,
                results,
            } => {
                for (r, &lane) in results.iter().zip(lanes) {
                    let Some(v) = values.get(usize::from(lane)) else {
                        return Err(self.no("a lane shuffle names a lane past its values"));
                    };
                    let v = self.expr(v)?;
                    self.emit(&format!("l{r} = {v};"))?;
                }
                Ok(())
            }
            Stmt::Sample { .. } => self.sample(s),
            Stmt::Print { parts } => self.print(parts),
            Stmt::If { .. } | Stmt::For { .. } | Stmt::While { .. } => Control { w: self }.control(s),
            Stmt::Break => self.emit("break;"),
            Stmt::Continue => self.emit("continue;"),
            Stmt::Return => {
                for line in module::leave(self.d, self.ret) {
                    self.emit(&line)?;
                }
                Ok(())
            }
            Stmt::Call {
                callee,
                args,
                result,
            } if self.fns.is_some() => self.call(*callee, args, result.as_slice()),
            Stmt::CallTuple {
                callee,
                args,
                results,
            } if self.fns.is_some() => self.call(*callee, args, results),
            // U50 (unpopped 0.64): `Assume` is a pure value fact (undefined behaviour on a device when false, so omitting it
            // cannot change defined behaviour) and the migration note lets an emitter ignore it. Emitting nothing keeps every
            // kernel a front end gives a `multiple_of` fact; a hint is a later row, after the target's documented hint is read.
            Stmt::Assume { .. } => Ok(()),
            // U55 (unpopped 0.66): a scheduling hint (`sched_barrier`-style) means nothing and ignoring it is always correct (the
            // migration note); it is never a fence or a barrier. Omitted; no AMD lowering is spelled.
            Stmt::ScheduleHint { .. } => Ok(()),
            other => Err(self.no(format!(
                "`Stmt::{}` is not lowered (v1: Let, Load, Assign, Store, MaskedLoad, MaskedStore, Barrier, Fence, atomics where the dialect spells them, control flow){}",
                stmt_name(other),
                crate::coverage::not_lowered_note(other).map_or_else(String::new, |n| format!(": {n}"))
            ))),
        }
    }

    /// `lR = fnC(args, outs);` (ROADMAP 8g): a buffer argument is not passed, it names the instance called. `dests`
    /// takes the callee's values in order; a `Call` of a callee with several takes the first.
    fn call(&mut self, callee: u32, args: &[CallArg], dests: &[u32]) -> Result<(), LowerError> {
        let values = self
            .fns
            .and_then(|f| f.get(callee as usize))
            .map_or(0, |f| f.all_results().count());
        let mut text: Vec<String> = self
            .d
            .call_prefix()
            .iter()
            .map(|a| (*a).to_string())
            .collect();
        let bind = module::bind_of(self.bind, args);
        for t in module::targets_of(&bind) {
            let name = t.name();
            let passed = match t {
                module::Target::Buffer(_) => self.d.buffer_argument(&name, false, false),
                module::Target::Alloc(_) => self.d.array_argument(&name, false, false),
            };
            if passed.is_some() {
                text.push(name);
            }
        }
        let Some(by_value) = module::value_args(self.kernel, args) else {
            return Err(self.no("this argument to a device call is not lowered yet"));
        };
        for e in &by_value {
            text.push(self.expr(e)?);
        }
        let mut scratch = Vec::new();
        for i in 1..values {
            let var = match dests.get(i) {
                Some(l) => format!("l{l}"),
                None => {
                    self.pins += 1;
                    let var = format!("d{}", self.pins);
                    scratch.push(self.d.scratch(&var, self.sc.signed));
                    var
                }
            };
            text.push(self.d.out_argument(&var));
        }
        for line in scratch {
            self.emit(&line)?;
        }
        let name = module::name_of(callee as usize, &bind);
        let call = format!("{name}({});", text.join(", "));
        match dests.first() {
            Some(l) => self.emit(&format!("l{l} = {call}")),
            None => self.emit(&call),
        }
    }

    /// In a viewed kernel, each scalar parameter's local starts at its value in the params block.
    fn scalar_params(&mut self) -> Result<(), LowerError> {
        if !self.sc.viewed {
            return Ok(());
        }
        for (i, p) in self.kernel.params.iter().enumerate() {
            if let ParamKind::Scalar { local, .. } = p.kind {
                let Some(v) = self.d.scalar_param(i) else {
                    return Err(self.no("a scalar parameter has no spelling here"));
                };
                self.line(&format!("l{local} = {v};"));
            }
            if let ParamKind::Struct { fields } = &p.kind {
                for (k, f) in fields.iter().enumerate() {
                    let Some(v) = self.d.struct_field_param(i, k) else {
                        return Err(self.no("a struct parameter has no spelling here"));
                    };
                    self.line(&format!("l{} = {v};", f.local));
                }
            }
        }
        Ok(())
    }

    fn data(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init: v } | Stmt::Assign { local, value: v } => {
                let v = self.expr(v)?;
                self.emit(&format!("l{local} = {v};"))
            }
            Stmt::Load { local, place } => {
                let mut at = Places { w: self };
                if let Some((name, index, elem, writable)) = at.packed(place)? {
                    let Some(e) = self.d.packed_load(&name, &index, elem, writable) else {
                        return Err(self.no(format!("a packed {elem:?} load has no spelling here")));
                    };
                    return self.emit(&format!("l{local} = {e};"));
                }
                let (e, pun) = at.accessed(place)?;
                let mut e = at.read_of(place, e)?;
                if let Some((stored, value)) = pun {
                    e = at.w.punned(&e, stored, value)?;
                }
                if let Some(elem) = at.buffer_elem(place) {
                    e = self.d.buffer_read(elem, e);
                }
                self.emit(&format!("l{local} = {e};"))
            }
            Stmt::Store { place, value } => {
                if let Some((name, index, elem, _)) = (Places { w: self }).packed(place)? {
                    let v = self.expr(value)?;
                    let Some(lines) = self.d.packed_store(&name, &index, elem, &v) else {
                        return Err(
                            self.no(format!("a packed {elem:?} store has no spelling here"))
                        );
                    };
                    return lines.iter().try_for_each(|l| self.emit(l));
                }
                let (e, pun) = Places { w: self }.accessed(place)?;
                let v = self.expr(value)?;
                let mut v = match pun {
                    // A float is pinned before its bits are taken, so its multiplies and adds are not fused.
                    Some((stored, value @ ElementKind::F32)) => {
                        let v = self.pinned_elem(v, value)?;
                        self.punned(&v, value, stored)?
                    }
                    Some((stored, value)) => self.punned(&v, value, stored)?,
                    None => self.pinned(v, place)?,
                };
                if let Some(elem) = (Places { w: self }).buffer_elem(place) {
                    v = self.d.buffer_write(elem, v);
                }
                let text = Places { w: self }.write_of(place, &e, &v)?;
                self.emit(&text)
            }
            _ => unreachable!("`stmt` routes only data statements here"),
        }
    }

    /// Predicated access (ROADMAP 9e): a guarded plain access, so the memory is not touched where the mask is false
    /// (no bounds check, no race record: exactly the IR's meaning). `MaskedLoad` is
    /// `if (mask) { l = element; } else { l = fill; }`, `MaskedStore` is `if (mask) { element = value; }`; each goes
    /// through the plain `Load` / `Store` path, so an atomically typed buffer and a pinned float value behave as there.
    fn masked(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => {
                let t = self.condition(mask)?;
                self.line(&format!("if {t} {{"));
                self.guarded(&Stmt::Load {
                    local: *local,
                    place: place.clone(),
                })?;
                self.line("} else {");
                self.guarded(&Stmt::Assign {
                    local: *local,
                    value: fill.clone(),
                })?;
                self.emit("}")
            }
            Stmt::MaskedStore { place, value, mask } => {
                let t = self.condition(mask)?;
                self.line(&format!("if {t} {{"));
                self.guarded(&Stmt::Store {
                    place: place.clone(),
                    value: value.clone(),
                })?;
                self.emit("}")
            }
            _ => unreachable!("`stmt` routes only masked statements here"),
        }
    }

    /// One data statement one level deeper (the depth is restored on an error too).
    fn guarded(&mut self, s: &Stmt) -> Result<(), LowerError> {
        self.depth += 1;
        let r = self.data(s);
        self.depth -= 1;
        r
    }

    fn sync(&mut self, s: &Stmt) -> Result<(), LowerError> {
        let text = match s {
            Stmt::Barrier {
                scope,
                kind: BarrierKind::Full,
            } => self.d.barrier(*scope),
            Stmt::Fence { scope, order } => self.d.fence(*scope, *order),
            _ => None,
        };
        let Some(text) = text else {
            return Err(self.no(format!(
                "`Stmt::{}` at this scope or kind has no {} spelling",
                stmt_name(s),
                self.d.name()
            )));
        };
        self.emit(&text)
    }

    /// A ruled subgroup collective (board 506 "A"): the dialect spells the expression, the walker assigns it to the statement's result
    /// local. Reached only for a dialect that [`Dialect::subgroup_collectives`] and a kind of [`crate::collective_is_ruled`]; the by-name decline
    /// has already refused every other `Collective`, and `check_kernel` every divergent placement.
    fn collective(&mut self, s: &Stmt) -> Result<(), LowerError> {
        let Stmt::Collective {
            kind,
            value,
            result,
            scope,
        } = s
        else {
            unreachable!("`stmt` routes only collectives here");
        };
        if !self.d.subgroup_collectives() || !crate::collective_is_ruled(kind, *scope) {
            return Err(self.no(format!(
                "`Stmt::Collective` ({kind:?} at {scope:?}) is not lowered by this dialect"
            )));
        }
        self.no_packed(value, "collective value")?;
        let value_elem = self.elem_of(value)?;
        let value = self.expr(value)?;
        let operand_expr = match kind {
            CollectiveKind::Shuffle { operand, .. } => Some(operand),
            CollectiveKind::Broadcast { lane } => Some(lane),
            _ => None,
        };
        let (operand, operand_const) = match operand_expr {
            Some(e) => {
                let text = self.expr(e)?;
                let constant = match e {
                    ScalarExpr::ConstInt(v, _) => i64::try_from(*v).ok(),
                    _ => None,
                };
                (Some(text), constant)
            }
            None => (None, None),
        };
        let subgroup = self
            .kernel
            .launch
            .and_then(|l| l.subgroup)
            .map(|g| (g.min, g.max));
        let call = SubgroupCollective {
            kind,
            value,
            value_elem,
            operand,
            operand_const,
            signed: self.sc.signed,
            subgroup,
        };
        let rhs = self
            .d
            .subgroup_collective(&call)
            .map_err(|why| self.no(format!("`Stmt::Collective` ({kind:?}): {why}")))?;
        self.emit(&format!("l{result} = {rhs};"))
    }
}

/// The elements a place names, and how they are read and written.
struct Places<'w, 'a> {
    w: &'w mut W<'a>,
}

impl Places<'_, '_> {
    /// `(buffer, element index, type, writable)` when `place` is an element of a buffer the dialect keeps packed in
    /// 32-bit words; `None` for any other place.
    fn packed(
        &mut self,
        place: &Place,
    ) -> Result<Option<(String, String, ElementKind, bool)>, LowerError> {
        let Place::Logical { coords, .. } = place else {
            return Ok(None);
        };
        let Some(elem) = self.buffer_elem(place).filter(|e| is_narrow_int(*e)) else {
            return Ok(None);
        };
        if !self.w.d.packed_narrow() {
            return Ok(None);
        }
        let Some(name) = place_name(place) else {
            return Ok(None);
        };
        let writable = self
            .w
            .sc
            .buffers
            .iter()
            .any(|b| b.name == name && b.role != BufferRole::Read);
        let index = if self.w.sc.viewed {
            let coords = coords
                .iter()
                .map(|c| self.w.expr(c))
                .collect::<Result<Vec<_>, _>>()?;
            let Place::Logical { buffer, .. } = place else {
                unreachable!("matched above");
            };
            let Some(at) = self.w.d.view_offset(*buffer, &coords) else {
                return Err(self.w.no("a strided view has no spelling here"));
            };
            at
        } else {
            let [coord] = coords.as_slice() else {
                return Err(self.w.no(format!(
                    "place {place:?} is not lowered (v1: one-coordinate buffer or shared element)"
                )));
            };
            self.w.expr(coord)?
        };
        Ok(Some((name, index, elem, writable)))
    }

    /// A viewed buffer element: every coordinate through the view.
    fn viewed_element(&mut self, buffer: u32, coords: &[ScalarExpr]) -> Result<String, LowerError> {
        let coords = coords
            .iter()
            .map(|c| self.w.expr(c))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(at) = self.w.d.view_offset(buffer, &coords) else {
            return Err(self.w.no("a strided view has no spelling here"));
        };
        Ok(self.w.d.index(&format!("b{buffer}"), &at, true))
    }

    /// The element a `Load` or `Store` reaches: [`Self::element`], or a byte-addressed place (ROADMAP 8h). Atomics call
    /// `element` directly, so a raw atomic stays declined. The second value is `(stored type, accessed type)` when the
    /// place puns.
    fn accessed(
        &mut self,
        place: &Place,
    ) -> Result<(String, Option<(ElementKind, ElementKind)>), LowerError> {
        let (name, offset, elem, base, is_buffer) = match place {
            Place::Raw {
                buffer,
                byte_offset,
                elem,
            } if !self.w.sc.viewed => {
                let slot = usize::try_from(*buffer).expect("buffer id fits usize");
                let ParamKind::Buffer { elem: base, .. } = self.w.kernel.params[slot].kind else {
                    return Err(self.w.no("a Raw place over a non-buffer"));
                };
                (format!("b{buffer}"), byte_offset, *elem, base, true)
            }
            Place::AllocRaw {
                alloc,
                byte_offset,
                elem,
            } => {
                let slot = usize::try_from(*alloc).expect("alloc id fits usize");
                let base = self.w.kernel.allocs[slot].elem;
                (format!("a{alloc}"), byte_offset, *elem, base, false)
            }
            _ => return Ok((self.element(place)?, None)),
        };
        let offset = self.w.expr(offset)?;
        let int = |t| matches!(t, ElementKind::I32 | ElementKind::U32);
        let word = |t| int(t) || t == ElementKind::F32;
        let own = elem == base && int(elem) && elem == self.w.kernel.compute;
        let puns =
            elem != base && word(elem) && word(base) && self.w.d.bitcast("", base, elem).is_some();
        let index = self.w.d.raw_index(&offset).filter(|_| own || puns);
        let Some(index) = index else {
            return Err(self.w.no(format!("place {place:?} is not lowered")));
        };
        Ok((
            self.w.d.index(&name, &index, is_buffer),
            puns.then_some((base, elem)),
        ))
    }

    /// The element `place` names, as an lvalue or rvalue.
    pub(super) fn element(&mut self, place: &Place) -> Result<String, LowerError> {
        match place {
            Place::Logical { buffer, coords } if self.w.sc.viewed => {
                return self.viewed_element(*buffer, coords);
            }
            _ => {}
        }
        if !place_ok(place) {
            return Err(self.w.no(format!(
                "place {place:?} is not lowered (v1: one-coordinate buffer or shared element)"
            )));
        }
        let (name, idx, is_buffer) = match place {
            // A parameter bound to an array was rewritten to it (`module::instance`).
            Place::Logical { buffer, coords } => {
                let b = module::bound(self.w.bind, *buffer).name();
                (b, &coords[0], true)
            }
            Place::Alloc { alloc, index } => (format!("a{alloc}"), index, false),
            _ => unreachable!("place_ok admits two forms"),
        };
        let idx = self.w.expr(idx)?;
        Ok(self.w.d.index(&name, &idx, is_buffer))
    }

    /// The declared element type of the buffer `place` addresses (`None` for a shared or private array).
    fn buffer_elem(&self, place: &Place) -> Option<ElementKind> {
        let Place::Logical { buffer, .. } = place else {
            return None;
        };
        let name = format!("b{buffer}");
        self.w
            .sc
            .buffers
            .iter()
            .find(|b| b.name == name)
            .map(|b| b.elem)
    }

    /// Whether `place` addresses an atomically typed buffer or array.
    fn is_atomic(&self, place: &Place) -> bool {
        place_name(place).is_some_and(|n| self.w.sc.atomic.contains(&n))
    }

    /// The read of `elem`: itself, or the dialect's atomic load when the buffer is atomically typed.
    fn read_of(&self, place: &Place, elem: String) -> Result<String, LowerError> {
        if !self.is_atomic(place) {
            return Ok(elem);
        }
        self.w.d.atomic_load(&elem).ok_or_else(|| {
            self.w
                .no("an atomically typed buffer has no atomic load here")
        })
    }

    /// The write of `value` to `elem`: a plain assignment, or the dialect's atomic store.
    fn write_of(&self, place: &Place, elem: &str, value: &str) -> Result<String, LowerError> {
        if !self.is_atomic(place) {
            return Ok(format!("{elem} = {value};"));
        }
        self.w.d.atomic_store(elem, value).ok_or_else(|| {
            self.w
                .no("an atomically typed buffer has no atomic store here")
        })
    }
}

/// `If`, `While` and `For`.
struct Control<'w, 'a> {
    w: &'w mut W<'a>,
}

impl Control<'_, '_> {
    fn control(&mut self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::If { cond, then, els } => self.lower_if(cond, then, els),
            Stmt::While { cond, body } => self.lower_while(cond, body),
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => self.lower_for(*local, [start, end, step], body),
            _ => unreachable!("`stmt` routes only control statements here"),
        }
    }

    fn lower_if(&mut self, cond: &ScalarExpr, then: &Block, els: &Block) -> Result<(), LowerError> {
        let t = self.w.condition(cond)?;
        self.w.line(&format!("if {t} {{"));
        self.w.nested(then)?;
        if !els.0.is_empty() {
            self.w.line("} else {");
            self.w.nested(els)?;
        }
        self.w.emit("}")
    }

    fn lower_while(&mut self, cond: &ScalarExpr, body: &Block) -> Result<(), LowerError> {
        self.w.line("while (true) {");
        self.w.depth += 1;
        let c = self.w.condition(cond);
        let r = c.and_then(|t| {
            self.w.line(&format!("if (!{t}) {{ break; }}"));
            self.w.block(body).map(drop)
        });
        self.w.depth -= 1;
        r?;
        self.w.emit("}")
    }

    /// The loop test: `i < end` for a positive step, `i > end` for a negative one (`I32` only); a
    /// zero step is false.
    fn counted_test(&self, i: &str, e: &str, s: &str, signed: bool) -> String {
        let zero = if self.w.sc.float || self.w.sc.viewed {
            // A float kernel's counter is an integer local, not the compute dtype.
            if signed { "0" } else { "0u" }.to_string()
        } else {
            self.w.d.lit(0, signed)
        };
        if signed {
            format!("(({s} > {zero} && {i} < {e}) || ({s} < {zero} && {i} > {e}))")
        } else {
            format!("({s} != {zero} && {i} < {e})")
        }
    }

    fn lower_for(
        &mut self,
        local: u32,
        [start, end, step]: [&ScalarExpr; 3],
        body: &Block,
    ) -> Result<(), LowerError> {
        let n = self.w.loops;
        self.w.loops += 1;
        self.w.line("{");
        self.w.depth += 1;
        let r = self.for_in_scope(local, n, [start, end, step], body);
        self.w.depth -= 1;
        r?;
        self.w.emit("}")
    }

    /// The counter local's element type and whether it is signed: the compute dtype's own, except in
    /// a float kernel, whose counters are `I32`/`U32` locals.
    fn counter(&self, local: u32) -> (ElementKind, bool) {
        if !self.w.sc.float && !self.w.sc.viewed && !self.w.sc.index64 && !self.w.sc.other_sign {
            return (self.w.kernel.compute, self.w.sc.signed);
        }
        let kind = self.w.kernel.locals[usize::try_from(local).expect("local id fits usize")].elem;
        (kind, matches!(kind, ElementKind::I32 | ElementKind::I64))
    }

    fn for_in_scope(
        &mut self,
        local: u32,
        n: u32,
        [start, end, step]: [&ScalarExpr; 3],
        body: &Block,
    ) -> Result<(), LowerError> {
        let (kind, signed) = self.counter(local);
        let (start, end, step) = (self.w.expr(start)?, self.w.expr(end)?, self.w.expr(step)?);
        let (eb, sb) = (format!("e{n}"), format!("s{n}"));
        let typed =
            self.w.sc.float || self.w.sc.viewed || self.w.sc.index64 || self.w.sc.other_sign;
        let (end_decl, step_decl) = if typed {
            let ty = self.w.d.type_name(kind).unwrap_or_default();
            (
                self.w.d.temp_typed(&ty, &eb, &end),
                self.w.d.temp_typed(&ty, &sb, &step),
            )
        } else {
            (
                self.w.d.bound(&eb, &end, signed),
                self.w.d.bound(&sb, &step, signed),
            )
        };
        self.w.line(&end_decl);
        self.w.line(&step_decl);
        let (i, e, s) = (format!("l{local}"), format!("e{n}"), format!("s{n}"));
        let test = self.counted_test(&i, &e, &s, signed);
        self.w.line(&format!(
            "for ({i} = {start}; {test}; {i} = ({i} + {s})) {{"
        ));
        self.w.nested(body)?;
        self.w.emit("}")
    }
}
