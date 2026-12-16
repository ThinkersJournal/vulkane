// SPDX-License-Identifier: MIT OR Apache-2.0
//! The WGSL spellings the shared walker (`vulkane-kernel-text`) asks for (ROADMAP rows 8a, 8b, 8g).
//!
//! WGSL is not C-family (no ternary, `select(f, t, cond)`, `var<storage>` declarations, a
//! `@compute @workgroup_size` entry), so this is its own dialect. **Gaps stated, not hidden:**
//! a `Fence` has no WGSL form (only a barrier orders memory), so it is a typed decline, as are a
//! subgroup, device or cluster barrier; `workgroupBarrier()` must sit in uniform control flow, which
//! `check_kernel` enforces before any text is written (`BarrierDivergent`); a `Write` buffer is
//! `read_write` (WGSL has no write-only storage); and every `MemoryOrder` is moot because WGSL
//! atomics are relaxed only.
//!
//! **Subgroup collectives (board 506 "A", narrowed; CireSnave 2026-11-26).** The ruled reductions, shuffles, votes and broadcasts lower to
//! WGSL `subgroup*` built-ins (WGSL spec, section 17.12, read from `gpuweb/gpuweb` `wgsl/index.bs` on 2026-11-26), with `enable subgroups;`
//! and the `subgroup_invocation_id` / `subgroup_size` entry built-ins. **Acts on active invocations; the checker guard admits only uniform
//! placements:** every call sits where `check_kernel` (unpopped 0.59.1 and later) has accepted it, so a collective after a lane-divergent
//! `Return` (`CollectiveAfterReturn`) or under lane-divergent control (`BarrierDivergent`) never reaches this dialect. Spelled exactly,
//! or declined by name: `Idx` reads lane `operand mod subgroup_size` (an explicit modulo); `Up`, `Down` and `Xor` take a CONSTANT
//! `delta` or `mask` (WGSL requires them uniform and at most 127) and read the lane's own value when the source lane is outside the subgroup
//! (an explicit `select`, as the IR's oracle does and as WGSL's indeterminate result does not); a `Broadcast` lane must be a constant below the
//! launch's stated minimum subgroup size (WGSL: `id` "must be a const-expression"); `Ballot` needs a launch that states a subgroup size of at
//! most 32 (the IR ballot is a 32-bit mask). Scans, user combines, `CollectiveTuple` and block scope stay refused by name (board 434 C).
//! Ruled 2026-11-26 (board 506 A).

use std::fmt::Write;

use unpopped::backend::VectorOp;
use unpopped::exec::{ExecId, Scope};
use unpopped::ir::{BinaryOp, ReduceOp, RoundMode, UnaryOp};
use unpopped::kernel::{AtomicOp, BufferRole, CollectiveKind, MemoryOrder, ShuffleMode, VoteKind};
use unpopped::kernel_interface::ParamsBlock;
use unpopped_vocab::ElementKind;
use vulkane_kernel_text::{BIT_OPS, COMPARISONS, Dialect, Layout, SubgroupCollective, operator};

/// The WGSL dialect of [`vulkane_kernel_text::lower_kernel`].
#[derive(Clone, Debug, Default)]
pub(crate) struct WgslKernel {
    /// The lane count of each local of a kernel kept as native vectors; empty otherwise.
    pub(crate) lanes: Vec<u8>,
    /// The params block of a viewed kernel.
    pub(crate) params: Option<ParamsBlock>,
}

fn ty(signed: bool) -> &'static str {
    if signed { "i32" } else { "u32" }
}

fn axis(a: u8) -> Option<char> {
    ["x", "y", "z"]
        .get(usize::from(a))
        .and_then(|s| s.chars().next())
}

/// The bits of an 8- or 16-bit integer type; `None` for any other.
fn width(e: ElementKind) -> Option<u32> {
    match e {
        ElementKind::I8 | ElementKind::U8 => Some(8),
        ElementKind::I16 | ElementKind::U16 => Some(16),
        _ => None,
    }
}

/// Whether a value of integer type `e` is held in an `i32`.
fn is_signed(e: ElementKind) -> bool {
    matches!(e, ElementKind::I8 | ElementKind::I16 | ElementKind::I32)
}

/// The element type of a buffer or array: `atomic<T>` when the kernel applies an atomic to it.
fn element(t: &str, atomic: bool) -> String {
    if atomic {
        format!("atomic<{t}>")
    } else {
        t.to_string()
    }
}

impl WgslKernel {
    fn declarations(&self, layout: &Layout) -> String {
        let t = ty(layout.signed);
        let mut s = String::new();
        for b in &layout.buffers {
            if b.spec_local.is_some() {
                let one = if layout.signed { "1" } else { "1u" };
                let _ = writeln!(s, "@id({}) override {}: {t} = {one};", b.binding, b.name);
                continue;
            }
            let access = if b.role == BufferRole::Read {
                "read"
            } else {
                "read_write"
            };
            // An 8- or 16-bit buffer is its bytes in `u32` words, atomic when written (see `packed_store`).
            let elem = if width(b.elem).is_some() {
                element("u32", b.role != BufferRole::Read)
            } else {
                element(t, b.atomic)
            };
            let _ = writeln!(
                s,
                "@group(0) @binding({}) var<storage, {access}> {}: array<{elem}>;",
                b.binding, b.name
            );
        }
        if let Some(p) = &self.params {
            // WGSL has no `i64`: a stride or base is a `vec2<u32>` (low word first), which WGSL places where the
            // stated layout places the `i64` (size 8, alignment 8).
            s.push_str("struct Params {\n");
            for f in &p.fields {
                let ty = match f.ty {
                    ElementKind::I64 => "vec2<u32>",
                    ElementKind::I32 => "i32",
                    _ => "u32",
                };
                let _ = writeln!(s, "    {}: {ty},", f.name);
            }
            let _ = writeln!(
                s,
                "}}\n@group(0) @binding({}) var<uniform> params: Params;",
                layout.buffers.len()
            );
        }
        for a in &layout.shared {
            let class = if a.private { "private" } else { "workgroup" };
            let len = a.len_spec.clone().unwrap_or_else(|| a.len.to_string());
            let _ = writeln!(
                s,
                "var<{class}> {}: array<{}, {len}>;",
                a.name,
                element(t, a.atomic)
            );
        }
        s
    }
}

impl Dialect for WgslKernel {
    fn name(&self) -> &'static str {
        "wgsl"
    }

    fn view_offset(&self, buffer: u32, coords: &[String]) -> Option<String> {
        self.params.as_ref()?;
        // The low word of each `i64`, in wrapping `i32` arithmetic: the low 32 bits of the exact offset, which is the
        // offset itself for every in-range element.
        let mut at = format!("bitcast<i32>(params.b{buffer}_base.x)");
        for (d, c) in coords.iter().enumerate() {
            let _ = write!(
                at,
                " + i32({c}) * bitcast<i32>(params.b{buffer}_stride{d}.x)"
            );
        }
        Some(at)
    }

    fn raw_index(&self, byte_offset: &str) -> Option<String> {
        // The shift count is `u32` whatever the offset's signedness.
        Some(format!("(({byte_offset}) >> 2u)"))
    }

    fn bitcast(&self, x: &str, from: ElementKind, to: ElementKind) -> Option<String> {
        use ElementKind::{I32, U32};
        // Float kernels are declined here, so only the two integers pun.
        let t = match (from, to) {
            (I32, U32) => "u32",
            (U32, I32) => "i32",
            _ => return None,
        };
        Some(format!("bitcast<{t}>({x})"))
    }

    fn int_bits(&self, op: UnaryOp, x: &str, _signed: bool) -> Option<String> {
        // Each takes `i32` or `u32` and returns the type it was given.
        let f = match op {
            UnaryOp::Popc => "countOneBits",
            UnaryOp::Brev => "reverseBits",
            _ => return None,
        };
        Some(format!("{f}({x})"))
    }

    fn scalar_param(&self, param: usize) -> Option<String> {
        self.params.as_ref().map(|_| format!("params.p{param}"))
    }

    fn type_name(&self, t: ElementKind) -> Option<String> {
        (matches!(t, ElementKind::I32 | ElementKind::U32) || width(t).is_some())
            .then(|| ty(is_signed(t)).to_string())
    }

    fn temp_typed(&self, t: &str, name: &str, rhs: &str) -> String {
        format!("let {name}: {t} = {rhs};")
    }

    fn convert(
        &self,
        x: &str,
        from: ElementKind,
        to: ElementKind,
        _round: RoundMode,
    ) -> Option<String> {
        // `i32(u32)` and `u32(i32)` reinterpret the bits, so this wraps. A narrow value is already extended in its
        // word; narrowing takes the low bits, and `extractBits` extends them by the signedness it is given.
        let int = |t| matches!(t, ElementKind::I32 | ElementKind::U32) || width(t).is_some();
        if !int(from) || !int(to) {
            return None;
        }
        let word = format!("{}({x})", ty(is_signed(to)));
        Some(match width(to) {
            Some(bits) => format!("extractBits({word}, 0u, {bits}u)"),
            None => word,
        })
    }

    fn narrow_ints(&self) -> bool {
        true
    }

    fn packed_narrow(&self) -> bool {
        true
    }

    fn packed_load(
        &self,
        name: &str,
        index: &str,
        elem: ElementKind,
        writable: bool,
    ) -> Option<String> {
        let bits = width(elem)?;
        let per = 32 / bits;
        let at = format!("{name}[u32({index}) / {per}u]");
        let word = if writable {
            format!("atomicLoad(&{at})")
        } else {
            at
        };
        let word = if is_signed(elem) {
            format!("bitcast<i32>({word})")
        } else {
            word
        };
        Some(format!(
            "extractBits({word}, (u32({index}) % {per}u) * {bits}u, {bits}u)"
        ))
    }

    /// Two atomics, clearing the element's bits and then setting them, so a store to a neighbouring element of the
    /// same word is never lost. Two invocations storing to ONE element is a data race in the IR already.
    fn packed_store(
        &self,
        name: &str,
        index: &str,
        elem: ElementKind,
        value: &str,
    ) -> Option<Vec<String>> {
        let bits = width(elem)?;
        let per = 32 / bits;
        let mask = (1u32 << bits) - 1;
        let at = format!("&{name}[u32({index}) / {per}u]");
        let shift = format!("((u32({index}) % {per}u) * {bits}u)");
        Some(vec![
            format!("atomicAnd({at}, ~({mask}u << {shift}));"),
            format!("atomicOr({at}, (u32({value}) & {mask}u) << {shift});"),
        ])
    }

    fn float_refusal(&self) -> Option<&'static str> {
        Some(
            "WGSL has no float-control or contraction control (nothing like `precise`, `NoContraction` or `SignedZeroInfNanPreserve`), and its floating point evaluation rules let an implementation fuse a multiply and an add (a body of correctly rounded primitives is `correctly_rounded`, 0 ulp, in unpopped's precision contract, which a fused pair breaks) and leave NaN and infinity results indeterminate (subnormal flush alone is outside the contract's input domain and is not the reason), so a float kernel could not be held to that tier; naga writes none of those declarations either (`tests/kernel_float.rs` pins it)",
        )
    }

    fn prologue(&self, layout: &Layout) -> String {
        self.prologue_for(layout, false)
    }

    fn subgroup_collectives(&self) -> bool {
        true
    }

    fn subgroup_collective(&self, c: &SubgroupCollective<'_>) -> Result<String, String> {
        spell_subgroup_collective(c)
    }

    fn prologue_for(&self, layout: &Layout, collectives: bool) -> String {
        let t = ty(layout.signed);
        let [x, y, z] = layout.block;
        let mut s =
            String::from("// Generated by vulkane-wgsl-emit (lower_kernel): do not edit.\n");
        if collectives {
            // The enable directive precedes every declaration (WGSL spec, 4.1.1 Enable Extensions: the extension `subgroups`).
            s.push_str("enable subgroups;\n");
        }
        s.push_str(&self.declarations(layout));
        let _ = writeln!(s, "@compute @workgroup_size({x}, {y}, {z})");
        let extra = if collectives {
            ", @builtin(subgroup_invocation_id) sg_id: u32, @builtin(subgroup_size) sg_size: u32"
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "fn {}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>{extra}) {{",
            layout.name
        );
        for i in 0..layout.locals {
            let init = layout
                .spec_init(i)
                .map_or_else(|| self.lit(0, layout.signed), str::to_string);
            // A viewed kernel's counters and extents keep their own signedness, as does an 8- or 16-bit local and a
            // type pun's value of the other signedness.
            let other_sign = |e: ElementKind| {
                matches!(e, ElementKind::I32 | ElementKind::U32) && is_signed(e) != layout.signed
            };
            let own = layout
                .local_elems
                .get(i)
                .filter(|e| self.params.is_some() || width(**e).is_some() || other_sign(**e))
                .map(|e| is_signed(*e));
            let (t, init) = match own {
                Some(signed) => (ty(signed), self.lit(0, signed)),
                None => (t, init),
            };
            if let Some(n) = self.lanes.get(i).filter(|n| **n > 1) {
                let _ = writeln!(s, "    var l{i}: vec{n}<{t}> = vec{n}<{t}>({init});");
                continue;
            }
            let _ = writeln!(s, "    var l{i}: {t} = {init};");
        }
        s
    }

    fn function(
        &self,
        name: &str,
        params: usize,
        results: usize,
        locals: usize,
        signed: bool,
        _buffers: &[String],
    ) -> Option<String> {
        let t = ty(signed);
        // The entry's builtins are its parameters, so a function takes them too.
        let mut args = vec!["lid: vec3<u32>".to_string(), "wid: vec3<u32>".to_string()];
        args.extend((0..params).map(|a| format!("x{a}: {t}")));
        args.extend((1..results).map(|i| format!("o{i}: ptr<function, {t}>")));
        let ret = if results > 0 {
            format!(" -> {t}")
        } else {
            String::new()
        };
        let mut s = format!("fn {name}({}){ret} {{\n", args.join(", "));
        for i in 0..locals {
            let _ = writeln!(s, "    var l{i}: {t} = {};", self.lit(0, signed));
        }
        Some(s)
    }

    fn out_store(&self, i: usize, local: u32) -> String {
        format!("*o{i} = l{local};")
    }

    fn out_argument(&self, var: &str) -> String {
        format!("&{var}")
    }

    fn scratch(&self, name: &str, signed: bool) -> String {
        format!("var {name}: {};", ty(signed))
    }

    fn entry_marker(&self) -> &'static str {
        "@compute"
    }

    fn call_prefix(&self) -> &'static [&'static str] {
        &["lid", "wid"]
    }

    fn epilogue(&self) -> &'static str {
        "}\n"
    }

    fn lit(&self, v: i64, signed: bool) -> String {
        match (signed, v) {
            (true, i64::MIN..=-2_147_483_648) => "(-2147483647i - 1i)".to_string(),
            (true, ..=-1) => format!("({v}i)"),
            (true, _) => format!("{v}i"),
            (false, _) => format!("{v}u"),
        }
    }

    fn index(&self, name: &str, idx: &str, _is_buffer: bool) -> String {
        format!("{name}[{idx}]")
    }

    fn exec(&self, id: ExecId, signed: bool) -> Option<String> {
        let (var, a) = match id {
            ExecId::ThreadIdx(a) => ("lid", a),
            ExecId::BlockIdx(a) => ("wid", a),
            _ => return None,
        };
        let v = format!("{var}.{}", axis(a)?);
        Some(if signed { format!("i32({v})") } else { v })
    }

    fn binary(&self, op: BinaryOp, a: &str, b: &str, signed: bool) -> Option<String> {
        if let Some(sym) = operator(COMPARISONS, op) {
            let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
            return Some(format!("select({zero}, {one}, {a} {sym} {b})"));
        }
        if let Some(sym) = operator(BIT_OPS, op) {
            return Some(format!("({a} {sym} {b})"));
        }
        let sym = match op {
            BinaryOp::Min => return Some(format!("min({a}, {b})")),
            BinaryOp::Max => return Some(format!("max({a}, {b})")),
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
            _ => return None,
        };
        // A WGSL shift count is `u32`.
        let count = if signed {
            format!("(u32({b}) & 31u)")
        } else {
            format!("({b} & 31u)")
        };
        Some(format!("({a} {sym} {count})"))
    }

    fn native_vectors(&self) -> bool {
        self.params.is_none()
    }

    fn vector(&self, op: VectorOp, lanes: u8, args: &[String], signed: bool) -> Option<String> {
        Some(match (op, args) {
            (VectorOp::Pack, _) => format!("vec{lanes}<{}>({})", ty(signed), args.join(", ")),
            (VectorOp::Extract(i), [v]) => format!("{v}[{i}]"),
            (VectorOp::Add, [a, b]) => format!("({a} + {b})"),
            (VectorOp::Sub, [a, b]) => format!("({a} - {b})"),
            (VectorOp::Mul, [a, b]) => format!("({a} * {b})"),
            (VectorOp::Min, [a, b]) => format!("min({a}, {b})"),
            (VectorOp::Max, [a, b]) => format!("max({a}, {b})"),
            _ => return None,
        })
    }

    fn select(&self, cond: &str, a: &str, b: &str, signed: bool) -> String {
        format!("select({b}, {a}, {})", self.truthy(cond, signed))
    }

    fn temp(&self, name: &str, rhs: &str, signed: bool) -> String {
        format!("let {name}: {} = {rhs};", ty(signed))
    }

    fn bound(&self, name: &str, rhs: &str, signed: bool) -> String {
        self.temp(name, rhs, signed)
    }

    fn barrier(&self, scope: Scope) -> Option<String> {
        (scope == Scope::Block).then(|| "storageBarrier(); workgroupBarrier();".to_string())
    }

    fn typed_atomics(&self) -> bool {
        true
    }

    /// WGSL atomics act on workgroup and storage memory; a subgroup or cluster scope has no form.
    fn atomic_scope_ok(&self, scope: Scope) -> bool {
        matches!(scope, Scope::Block | Scope::Device)
    }

    fn atomic_load(&self, elem: &str) -> Option<String> {
        Some(format!("atomicLoad(&{elem})"))
    }

    fn atomic_store(&self, elem: &str, value: &str) -> Option<String> {
        Some(format!("atomicStore(&{elem}, {value});"))
    }

    fn atomic_rmw(&self, op: AtomicOp, elem: &str, value: &str) -> Option<String> {
        let f = match op {
            AtomicOp::Add => "atomicAdd",
            AtomicOp::Min => "atomicMin",
            AtomicOp::Max => "atomicMax",
            AtomicOp::And => "atomicAnd",
            AtomicOp::Or => "atomicOr",
            AtomicOp::Xor => "atomicXor",
            AtomicOp::Exchange => "atomicExchange",
            _ => return None,
        };
        Some(format!("{f}(&{elem}, {value})"))
    }

    /// `atomicCompareExchangeWeak` may fail with the element equal to `expected` (spuriously), which
    /// the IR's compare-exchange (the old value tells whether it swapped) cannot express; so the
    /// exchange is retried until it either swaps or sees a different value.
    fn atomic_cas_lines(
        &self,
        elem: &str,
        expected: &str,
        desired: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        let mut lines = vec![
            "{".to_string(),
            format!("    let cas_e = {expected};"),
            format!("    let cas_d = {desired};"),
            "    loop {".to_string(),
            format!("        let cas_r = atomicCompareExchangeWeak(&{elem}, cas_e, cas_d);"),
            "        if (cas_r.exchanged || cas_r.old_value != cas_e) {".to_string(),
        ];
        if let Some(l) = dest {
            lines.push(format!("            {l} = cas_r.old_value;"));
        }
        lines.extend(["            break;", "        }", "    }", "}"].map(String::from));
        Some(lines)
    }

    fn atomic_cas_weak_lines(
        &self,
        elem: &str,
        expected: &str,
        desired: &str,
        old: Option<&str>,
        stored: &str,
        order: MemoryOrder,
        failure: MemoryOrder,
        signed: bool,
    ) -> Option<Vec<String>> {
        // WGSL atomics carry no order operand: relaxed/relaxed only. One builtin call, no loop.
        if order != MemoryOrder::Relaxed || failure != MemoryOrder::Relaxed {
            return None;
        }
        let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
        let mut lines = vec![
            "{".to_string(),
            format!("    {}", self.temp("cas_x", expected, signed)),
            format!("    let cas_r = atomicCompareExchangeWeak(&{elem}, cas_x, {desired});"),
        ];
        if let Some(l) = old {
            lines.push(format!("    {l} = cas_r.old_value;"));
        }
        lines.push(format!(
            "    {stored} = select({zero}, {one}, cas_r.exchanged);"
        ));
        lines.push("}".to_string());
        Some(lines)
    }

    fn fence(&self, _scope: Scope, _order: MemoryOrder) -> Option<String> {
        None
    }
}

/// The WGSL expression of one ruled subgroup collective, or the reason it has no exact spelling here.
fn spell_subgroup_collective(c: &SubgroupCollective<'_>) -> Result<String, String> {
    let v = &c.value;
    match c.kind {
        CollectiveKind::Reduce(op) => {
            let f = match op {
                ReduceOp::Sum => "subgroupAdd",
                ReduceOp::Prod => "subgroupMul",
                ReduceOp::Max => "subgroupMax",
                ReduceOp::Min => "subgroupMin",
                ReduceOp::And => "subgroupAnd",
                ReduceOp::Or => "subgroupOr",
                ReduceOp::Xor => "subgroupXor",
                other => {
                    return Err(format!(
                        "the reduction {other:?} has no WGSL subgroup built-in"
                    ));
                }
            };
            Ok(format!("{f}({v})"))
        }
        CollectiveKind::Vote(kind) => {
            if c.signed {
                return Err(
                    "a vote's result is U32 but this kernel's locals are I32 (an I32 kernel has no U32 local)"
                        .to_string(),
                );
            }
            let pred = format!("({v} != 0u)");
            match kind {
                VoteKind::All => Ok(format!("select(0u, 1u, subgroupAll({pred}))")),
                VoteKind::Any => Ok(format!("select(0u, 1u, subgroupAny({pred}))")),
                VoteKind::Ballot => match c.subgroup {
                    // `subgroupBallot` is a `vec4<u32>` (x = invocations 0..31); the IR ballot is a 32-bit mask and a typed trap beyond 32 lanes.
                    Some((_, max)) if max <= 32 => Ok(format!("subgroupBallot({pred}).x")),
                    _ => Err(
                        "a Ballot needs a launch that states a subgroup size of at most 32 (the IR ballot is a 32-bit mask)"
                            .to_string(),
                    ),
                },
                other => Err(format!("the vote {other:?} has no WGSL subgroup built-in")),
            }
        }
        CollectiveKind::Broadcast { .. } => {
            let (Some(k), Some((min, _))) = (c.operand_const, c.subgroup) else {
                return Err(
                    "a Broadcast lane must be a constant below the launch's stated subgroup size (WGSL: `id` must be a const-expression)"
                        .to_string(),
                );
            };
            if k < 0 || k >= i64::from(min) {
                return Err(format!(
                    "the Broadcast lane {k} is outside the launch's stated minimum subgroup size {min}"
                ));
            }
            Ok(format!("subgroupBroadcast({v}, {k}u)"))
        }
        CollectiveKind::Shuffle { mode, .. } => match mode {
            ShuffleMode::Idx => {
                let op = c.operand.as_deref().unwrap_or("0u");
                // The IR reads lane `operand mod n` (Euclidean); WGSL needs an in-range lane.
                let lane = if c.signed {
                    format!("u32((({op} % i32(sg_size)) + i32(sg_size)) % i32(sg_size))")
                } else {
                    format!("({op} % sg_size)")
                };
                Ok(format!("subgroupShuffle({v}, {lane})"))
            }
            ShuffleMode::Up | ShuffleMode::Down | ShuffleMode::Xor => {
                let Some(k) = c.operand_const else {
                    return Err(
                        "a shuffle up, down or xor needs a CONSTANT delta or mask (WGSL requires it uniform; a constant is the case this emitter can prove)"
                            .to_string(),
                    );
                };
                if !(0..=127).contains(&k) {
                    return Err(format!(
                        "the delta or mask {k} is outside 0..=127 (WGSL: a constant above 127 is a shader-creation error)"
                    ));
                }
                Ok(match mode {
                    ShuffleMode::Up => {
                        format!("select({v}, subgroupShuffleUp({v}, {k}u), sg_id >= {k}u)")
                    }
                    ShuffleMode::Down => {
                        format!(
                            "select({v}, subgroupShuffleDown({v}, {k}u), {k}u < (sg_size - sg_id))"
                        )
                    }
                    _ => format!(
                        "select({v}, subgroupShuffleXor({v}, {k}u), (sg_id ^ {k}u) < sg_size)"
                    ),
                })
            }
            other => Err(format!(
                "the shuffle mode {other:?} has no WGSL subgroup built-in"
            )),
        },
        other => Err(format!(
            "the collective {other:?} has no WGSL subgroup built-in"
        )),
    }
}
