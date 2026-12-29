// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Call`, and the values a viewed kernel's scalar parameters start with.

use super::*;

/// `Call`, and the values a viewed kernel's scalar parameters start with.
pub(super) struct Calls<'w, 'a> {
    pub(super) w: &'w mut W<'a>,
}

impl Calls<'_, '_> {
    /// `lR = fnC(args, outs);` (ROADMAP 8g): a buffer argument is not passed, it names the instance called. `dests`
    /// takes the callee's values in order; a `Call` of a callee with several takes the first.
    pub(super) fn call(
        &mut self,
        callee: u32,
        args: &[CallArg],
        dests: &[u32],
    ) -> Result<(), LowerError> {
        let values = self
            .w
            .fns
            .and_then(|f| f.get(callee as usize))
            .map_or(0, |f| f.all_results().count());
        let mut text: Vec<String> = self
            .w
            .d
            .call_prefix()
            .iter()
            .map(|a| (*a).to_string())
            .collect();
        let bind = bind::bind_of(self.w.bind, args);
        for t in bind::targets_of(&bind) {
            let name = t.name();
            let passed = match t {
                bind::Target::Buffer(_) => self.w.d.buffer_argument(&name, false, false),
                bind::Target::Alloc(_) => self.w.d.array_argument(&name, false, false),
            };
            if passed.is_some() {
                text.push(name);
            }
        }
        let Some(by_value) = bind::value_args(self.w.kernel, args) else {
            return Err(self
                .w
                .no("this argument to a device call is not lowered yet"));
        };
        for e in &by_value {
            text.push(self.w.expr(e)?);
        }
        let mut scratch = Vec::new();
        for i in 1..values {
            let var = match dests.get(i) {
                Some(l) => format!("l{l}"),
                None => {
                    self.w.pins += 1;
                    let var = format!("d{}", self.w.pins);
                    scratch.push(self.w.d.scratch(&var, self.w.sc.signed));
                    var
                }
            };
            text.push(self.w.d.out_argument(&var));
        }
        for line in scratch {
            self.w.emit(&line)?;
        }
        let name = bind::name_of(callee as usize, &bind);
        let call = format!("{name}({});", text.join(", "));
        match dests.first() {
            Some(l) => self.w.emit(&format!("l{l} = {call}")),
            None => self.w.emit(&call),
        }
    }

    /// In a viewed kernel, each scalar parameter's local starts at its value in the params block.
    pub(super) fn scalar_params(&mut self) -> Result<(), LowerError> {
        if !self.w.sc.viewed {
            return Ok(());
        }
        for (i, p) in self.w.kernel.params.iter().enumerate() {
            if let ParamKind::Scalar { local, .. } = p.kind {
                let Some(v) = self.w.d.scalar_param(i) else {
                    return Err(self.w.no("a scalar parameter has no spelling here"));
                };
                self.w.line(&format!("l{local} = {v};"));
            }
            if let ParamKind::Struct { fields } = &p.kind {
                for (k, f) in fields.iter().enumerate() {
                    let Some(v) = self.w.d.struct_field_param(i, k) else {
                        return Err(self.w.no("a struct parameter has no spelling here"));
                    };
                    self.w.line(&format!("l{} = {v};", f.local));
                }
            }
        }
        Ok(())
    }
}
