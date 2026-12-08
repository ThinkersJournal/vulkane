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
use vulkane_kernel_text::{Bind, bind_of, bound, callee_refusal, name_of, reached};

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
    /// In a function with a result, the local it returns.
    ret: Option<u32>,
}

impl Kc<'_> {
    /// `OpReturn`, or `OpReturnValue` of the result local.
    pub(super) fn leave(&self) -> Result<(), LowerError> {
        let Some(local) = self.calls.as_ref().and_then(|c| c.ret) else {
            return lo(self.em.borrow_mut().b.ret());
        };
        let slot = usize::try_from(local).expect("local id fits usize");
        let (t, var) = (self.local_ty[slot], self.locals[slot]);
        let mut e = self.em.borrow_mut();
        let v = lo(e.b.load(t, None, var, None, []))?;
        lo(e.b.ret_value(v))
    }

    /// `OpFunctionCall` of the instance of `callee` that the buffer arguments name.
    pub(super) fn call(
        &self,
        callee: u32,
        args: &[CallArg],
        result: Option<u32>,
    ) -> Result<(), LowerError> {
        let calls = self.calls.as_ref().expect("`stmt` checked");
        let mut values = Vec::with_capacity(args.len());
        for a in args {
            match a {
                CallArg::Scalar(e) => values.push(self.expr(e)?),
                CallArg::Buffer(_) => {}
                _ => {
                    return Err(refuse(
                        self.kernel,
                        "a call argument that is not a scalar or a buffer is not lowered yet",
                    ));
                }
            }
        }
        let key = (callee as usize, bind_of(&calls.bind, args));
        let id = calls.ids[&key];
        let ret = {
            let mut e = self.em.borrow_mut();
            let ty = match result {
                Some(_) => e.t,
                None => e.b.type_void(),
            };
            lo(e.b.function_call(ty, None, id, values))?
        };
        match result {
            Some(local) => self.store_local(local, ret),
            None => Ok(()),
        }
    }
}

/// Write function `f` on the entry buffers `bind` as the `OpFunction` `id`.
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
                ParamKind::Buffer { .. } => from[bound(bind, b) as usize],
                _ => 0,
            })
            .collect()
    };
    kc.kernel = f;
    kc.bufs = remap(entry_bufs);
    kc.buf_elem = remap(entry_elem);
    let t = kc.t();
    let scalars: Vec<u32> = f
        .params
        .iter()
        .filter_map(|p| match p.kind {
            ParamKind::Scalar { local, .. } => Some(local),
            _ => None,
        })
        .collect();
    {
        let mut e = kc.em.borrow_mut();
        let ret = match f.result {
            Some(_) => t,
            None => e.b.type_void(),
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
        c.ret = f.result;
    }
    if !kc.block(&f.body)? {
        kc.leave()?;
    }
    lo(kc.em.borrow_mut().b.end_function())
}

impl<'k> Kc<'k> {
    /// Write every instance the entry reaches, after `main` (SPIR-V allows a call to a function defined later).
    pub(super) fn functions(&mut self, m: &'k Module) -> Result<(), LowerError> {
        let (bufs, elem) = (self.bufs.clone(), self.buf_elem.clone());
        let Some(calls) = &self.calls else {
            return Ok(());
        };
        let order: Vec<(Bind, usize, Word)> = calls
            .order
            .iter()
            .map(|key| (key.1.clone(), key.0, calls.ids[key]))
            .collect();
        for (bind, i, id) in order {
            function(self, &bufs, &elem, &m.fns[i], &bind, id)?;
        }
        Ok(())
    }
}

/// Lower function `entry` of `m`, and every function it calls, to one SPIR-V module.
pub(crate) fn lower_module(m: &Module, entry: u32) -> Result<GeneratedKernel, LowerError> {
    check_module(m, entry).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_module refused the module: {e:?}"),
    })?;
    let kernel = &m.fns[entry as usize];
    let (fam, block, grid) = checked_scope(kernel)?;
    if viewed(kernel) || !matches!(kernel.compute, ElementKind::I32 | ElementKind::U32) {
        return Err(refuse(
            kernel,
            "device calls are lowered in I32 and U32 kernels without views only",
        ));
    }
    let order = reached(m, entry);
    for (i, _) in &order {
        if let Some(why) = callee_refusal(&m.fns[*i], kernel.compute) {
            return Err(refuse(&m.fns[*i], why));
        }
    }
    let (mut kc, main) = begin_body(kernel, declare(kernel, fam), block, grid)?;
    let mut ids = HashMap::new();
    {
        let mut e = kc.em.borrow_mut();
        for key in &order {
            let id = e.b.id();
            e.b.name(id, name_of(key.0, &key.1));
            ids.insert(key.clone(), id);
        }
    }
    kc.calls = Some(Calls {
        ids,
        order,
        bind: Vec::new(),
        ret: None,
    });
    finish(kernel, kc, main, block, Some(m))
}
