// SPDX-License-Identifier: MIT OR Apache-2.0
//! A module with device calls (ROADMAP 8g): each function the entry reaches is an `OpFunction`, called by
//! `OpFunctionCall`. The limits and the instance naming are `vulkane-kernel-text`'s, shared with the text targets.
//!
//! A storage buffer is not passed (that needs variable pointers): a callee is written once for each set of the
//! entry's buffers it is called with, and addresses those variables directly.

use std::collections::HashMap;

use rspirv::spirv::{FunctionControl, Word};
use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::kernel::{CallArg, KernelFn, Module, ParamKind, check_module};
use unpopped_vocab::ElementKind;
use vulkane_kernel_text::{
    Bind, Target, bind_of, bound, callee_refusal, instance, name_of, reached, value_args,
    value_params,
};

use super::check::{checked_scope, viewed};
use super::declare::declare;
use super::{Kc, begin_body, declare_locals, finish, refuse};
use crate::ops::lo;

/// What the statement walk needs to lower a `Call`.
pub(super) struct Calls {
    /// `OpFunction` id of each `(function, binding)`.
    ids: HashMap<(usize, Bind), Word>,
    /// The instances, callees before callers.
    order: Vec<(usize, Bind)>,
    /// The binding of the function being written.
    bind: Bind,
    /// In a function with values, the locals holding them.
    ret: Vec<u32>,
    /// How many values each function of the module returns.
    counts: Vec<usize>,
    /// The struct a function of `n > 1` values returns.
    tuples: HashMap<usize, Word>,
}

impl Kc<'_> {
    /// `OpReturn`, or `OpReturnValue` of the value local (of a struct of them when there are several).
    pub(super) fn leave(&self) -> Result<(), LowerError> {
        let Some(calls) = self.calls.as_ref().filter(|c| !c.ret.is_empty()) else {
            return lo(self.em.borrow_mut().b.ret());
        };
        let mut e = self.em.borrow_mut();
        let mut values = Vec::with_capacity(calls.ret.len());
        for &local in &calls.ret {
            let slot = usize::try_from(local).expect("local id fits usize");
            let (t, var) = (self.local_ty[slot], self.locals[slot]);
            values.push(lo(e.b.load(t, None, var, None, []))?);
        }
        let v = match values[..] {
            [v] => v,
            _ => {
                let ty = calls.tuples[&values.len()];
                lo(e.b.composite_construct(ty, None, values))?
            }
        };
        lo(e.b.ret_value(v))
    }

    /// `OpFunctionCall` of the instance of `callee` that the buffer arguments name. `dests` takes its values in
    /// order; a `Call` of a callee with several takes the first.
    pub(super) fn call(
        &self,
        callee: u32,
        args: &[CallArg],
        dests: &[u32],
    ) -> Result<(), LowerError> {
        let calls = self.calls.as_ref().expect("`stmt` checked");
        let Some(by_value) = value_args(self.kernel, args) else {
            return Err(refuse(
                self.kernel,
                "this argument to a device call is not lowered yet",
            ));
        };
        let mut values = Vec::with_capacity(by_value.len());
        for e in &by_value {
            values.push(self.expr(e)?);
        }
        let key = (callee as usize, bind_of(&calls.bind, args));
        let id = calls.ids[&key];
        let count = calls.counts[key.0];
        let ret = {
            let mut e = self.em.borrow_mut();
            let ty = match count {
                0 => e.b.type_void(),
                1 => e.t,
                n => calls.tuples[&n],
            };
            lo(e.b.function_call(ty, None, id, values))?
        };
        for (i, &local) in (0u32..).zip(dests) {
            let v = if count > 1 {
                let mut e = self.em.borrow_mut();
                let t = e.t;
                lo(e.b.composite_extract(t, None, ret, [i]))?
            } else {
                ret
            };
            self.store_local(local, v)?;
        }
        Ok(())
    }
}

/// Write instance `f`, bound by `bind`, as the `OpFunction` `id`.
fn function<'k>(
    kc: &mut Kc<'k>,
    entry_bufs: &[Word],
    entry_elem: &[Word],
    f: &'k KernelFn,
    bind: &Bind,
    id: Word,
) -> Result<(), LowerError> {
    // Buffer `b` of the callee is the entry's variable `bound(bind, b)`.
    let remap = |from: &[Word]| -> Vec<Word> {
        (0u32..)
            .zip(&f.params)
            .map(|(b, p)| match p.kind {
                ParamKind::Buffer { .. } => match bound(bind, b) {
                    Target::Buffer(b) => from[b as usize],
                    // Its places were rewritten to the array.
                    Target::Alloc(_) => 0,
                },
                _ => 0,
            })
            .collect()
    };
    kc.kernel = f;
    kc.bufs = remap(entry_bufs);
    kc.buf_elem = remap(entry_elem);
    let t = kc.t();
    let scalars = value_params(f);
    {
        let mut e = kc.em.borrow_mut();
        let ret = match f.all_results().count() {
            0 => e.b.type_void(),
            1 => t,
            n => kc.calls.as_ref().expect("a module").tuples[&n],
        };
        let ty = e.b.type_function(ret, vec![t; scalars.len()]);
        lo(e.b.begin_function(ret, Some(id), FunctionControl::NONE, ty))?;
        let mut args = Vec::with_capacity(scalars.len());
        for _ in &scalars {
            args.push(lo(e.b.function_parameter(t))?);
        }
        lo(e.b.begin_block(None))?;
        kc.local_ty = vec![t; f.locals.len()];
        kc.locals = declare_locals(&mut e.b, &kc.local_ty);
        for (&local, arg) in scalars.iter().zip(args) {
            let var = kc.locals[usize::try_from(local).expect("local id fits usize")];
            lo(e.b.store(var, arg, None, []))?;
        }
    }
    if let Some(c) = kc.calls.as_mut() {
        c.bind.clone_from(bind);
        c.ret = f.all_results().collect();
    }
    if !kc.block(&f.body)? {
        kc.leave()?;
    }
    lo(kc.em.borrow_mut().b.end_function())
}

impl<'k> Kc<'k> {
    /// Write every instance the entry reaches, after `main` (SPIR-V allows a call to a function defined later).
    pub(super) fn functions(&mut self, instances: &'k [KernelFn]) -> Result<(), LowerError> {
        let (bufs, elem) = (self.bufs.clone(), self.buf_elem.clone());
        let Some(calls) = &self.calls else {
            return Ok(());
        };
        let order: Vec<(Bind, usize, Word)> = calls
            .order
            .iter()
            .map(|key| (key.1.clone(), key.0, calls.ids[key]))
            .collect();
        for ((bind, _, id), f) in order.into_iter().zip(instances) {
            function(self, &bufs, &elem, f, &bind, id)?;
        }
        Ok(())
    }
}

/// Lower function `entry` of `m`, and every function it calls, to one SPIR-V module.
pub(crate) fn lower_module(m: &Module, entry: u32) -> Result<GeneratedKernel, LowerError> {
    check_module(m, entry).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_module refused the module: {e:?}"),
    })?;
    if let Some(e) = vulkane_kernel_text::declined_extern("spirv", m, entry) {
        return Err(e);
    }
    let m = &*vulkane_kernel_text::rewrite_module_statements(m);
    let kernel = &m.fns[entry as usize];
    let (fam, block, grid) = checked_scope(kernel)?;
    if viewed(kernel) || !matches!(kernel.compute, ElementKind::I32 | ElementKind::U32) {
        return Err(refuse(
            kernel,
            "device calls are lowered in I32 and U32 kernels without views only",
        ));
    }
    let order = reached(m, entry);
    if let Some(why) = vulkane_kernel_text::array_argument_refusal(&order) {
        return Err(refuse(kernel, why));
    }
    for (i, _) in &order {
        if let Some(why) = callee_refusal(&m.fns[*i], kernel.compute) {
            return Err(refuse(&m.fns[*i], why));
        }
    }
    let instances: Vec<KernelFn> = order
        .iter()
        .map(|(i, bind)| instance(&m.fns[*i], kernel, bind))
        .collect();
    let (mut kc, main) = begin_body(kernel, declare(kernel, fam), block, grid)?;
    let mut ids = HashMap::new();
    let mut tuples = HashMap::new();
    {
        let mut e = kc.em.borrow_mut();
        for key in &order {
            let id = e.b.id();
            e.b.name(id, name_of(key.0, &key.1));
            ids.insert(key.clone(), id);
            let n = m.fns[key.0].all_results().count();
            if n > 1 {
                let t = e.t;
                tuples
                    .entry(n)
                    .or_insert_with(|| e.b.type_struct(vec![t; n]));
            }
        }
    }
    kc.calls = Some(Calls {
        ids,
        order,
        bind: Vec::new(),
        ret: Vec::new(),
        counts: m.fns.iter().map(|f| f.all_results().count()).collect(),
        tuples,
    });
    finish(kernel, kc, main, block, Some(&instances))
}
