// SPDX-License-Identifier: MIT OR Apache-2.0
//! The HLSL spellings the shared walker (`vulkane-kernel-text`) asks for, for the two families
//! `fishstringer-slang-emit` declines: a 32-bit integer kernel holding 8- or 16-bit integer buffers or
//! locals (ROADMAP row 8e), and the `I64`/`U64` kernels it does not lower, atomics included
//! (rows 8d, 8e).
//!
//! `dxc` compiles `int16_t`/`uint16_t` with `-enable-16bit-types` (SPIR-V `Int16` and
//! `StorageBuffer16BitAccess`), and has no 8-bit integer type at all, so a kernel holding an `I8` or
//! `U8` keeps every narrow buffer, 16-bit ones too, as its bytes in `uint` words
//! ([`Dialect::packed_narrow`]) and needs neither the flag nor a device feature. The compute dtype
//! stays 32-bit: a narrow value is reached and left through a wrapping `Cast`, exactly as in the other
//! arms.
//!
//! **Gaps stated, not hidden:** atomics only in a 64-bit kernel (`Interlocked*`, relaxed), no subgroup
//! ids, no scalar parameters (a specialization constant would be declared here but is untested, so it
//! is refused before any text is written), no float; a `Fence` at block or device scope is spelled,
//! others decline.

use std::fmt::Write;

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::exec::{ExecId, Scope};
use unpopped::ir::{BinaryOp, RoundMode};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, MemoryOrder, ParamKind, Place, Stmt,
};
use unpopped_vocab::ElementKind;
use vulkane_kernel_text::{BIT_OPS, COMPARISONS, Dialect, Layout, operator};

/// The `dxc` flag a 16-bit integer kernel needs: without it `int16_t` is a 32-bit alias.
const FLAG_16BIT: &str = "-enable-16bit-types";

/// The HLSL dialect of [`vulkane_kernel_text::lower_kernel`]: 32-bit integer kernels with 8- or
/// 16-bit storage, or (`wide`) `I64`/`U64` kernels.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct HlslKernel {
    wide: bool,
    /// Whether a wide kernel's compute dtype is signed (`I64`).
    signed: bool,
    /// Whether a 32-bit integer kernel has a 64-bit local (an element index).
    index64: bool,
    /// Whether narrow buffers are packed in `uint` words: the kernel holds an 8-bit type.
    packed: bool,
}

/// Whether `kernel` is a 32-bit integer kernel with a 64-bit local (ROADMAP row 8h).
pub(crate) fn has_index64(kernel: &KernelFn) -> bool {
    matches!(kernel.compute, ElementKind::I32 | ElementKind::U32)
        && kernel
            .locals
            .iter()
            .any(|l| matches!(l.elem, ElementKind::I64 | ElementKind::U64))
}

/// Whether a `Load` or `Store` of `kernel`, at any depth, is byte-addressed (ROADMAP row 8h).
pub(crate) fn has_raw_place(kernel: &KernelFn) -> bool {
    fn raw(place: &Place) -> bool {
        matches!(place, Place::Raw { .. } | Place::AllocRaw { .. })
    }
    fn any(block: &Block) -> bool {
        block.0.iter().any(|s| match s {
            Stmt::Load { place, .. }
            | Stmt::Store { place, .. }
            | Stmt::MaskedLoad { place, .. }
            | Stmt::MaskedStore { place, .. } => raw(place),
            Stmt::If { then, els, .. } => any(then) || any(els),
            Stmt::For { body, .. } | Stmt::While { body, .. } => any(body),
            _ => false,
        })
    }
    any(&kernel.body)
}

/// Whether `kernel` selects a buffer by a handle at any depth (ROADMAP row 9i).
pub(crate) fn has_bindless(kernel: &KernelFn) -> bool {
    fn any(block: &Block) -> bool {
        block.0.iter().any(|s| match s {
            Stmt::BindlessLoad { .. } | Stmt::BindlessStore { .. } => true,
            Stmt::If { then, els, .. } => any(then) || any(els),
            Stmt::For { body, .. } | Stmt::While { body, .. } => any(body),
            _ => false,
        })
    }
    any(&kernel.body)
}

/// Whether `kernel` has a `Print`, a `LaneShuffle` or an `AtomicCasWeak` at any depth (ROADMAP row 9h): statements this crate's own dialect
/// lowers because `fishstringer-slang-emit` declines them.
pub(crate) fn has_print(kernel: &KernelFn) -> bool {
    fn any(block: &Block) -> bool {
        block.0.iter().any(|s| match s {
            Stmt::Print { .. } | Stmt::LaneShuffle { .. } | Stmt::AtomicCasWeak { .. } => true,
            Stmt::If { then, els, .. } => any(then) || any(els),
            Stmt::For { body, .. } | Stmt::While { body, .. } => any(body),
            _ => false,
        })
    }
    any(&kernel.body)
}

/// The 8- and 16-bit integer element types the kernel's buffers and locals hold.
pub(crate) fn narrow_elems(kernel: &KernelFn) -> Vec<ElementKind> {
    let narrow = |t: ElementKind| {
        matches!(
            t,
            ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
        )
    };
    kernel
        .params
        .iter()
        .filter_map(|p| match &p.kind {
            ParamKind::Buffer { elem, .. } => Some(*elem),
            _ => None,
        })
        .chain(kernel.locals.iter().map(|l| l.elem))
        .filter(|t| narrow(*t))
        .collect()
}

fn has_8bit(narrow: &[ElementKind]) -> bool {
    narrow
        .iter()
        .any(|t| matches!(t, ElementKind::I8 | ElementKind::U8))
}

/// The extra `dxc` arguments `kernel` needs (beyond `-T cs_6_2 -E <entry> -spirv`): `-enable-16bit-types`
/// when it holds a 16-bit integer buffer or local and no 8-bit one, none otherwise.
pub(crate) fn dxc_args(kernel: &KernelFn) -> &'static [&'static str] {
    let narrow = narrow_elems(kernel);
    if narrow.is_empty() || has_8bit(&narrow) {
        &[]
    } else {
        &[FLAG_16BIT]
    }
}

/// Lower a kernel that holds 8- or 16-bit integers (`narrow` is non-empty), or decline it by name.
pub(crate) fn lower(
    backend: &str,
    kernel: &KernelFn,
    narrow: &[ElementKind],
) -> Result<GeneratedKernel, LowerError> {
    let decline = |detail: String| LowerError::UnsupportedKernel {
        detail: format!("{backend} backend: {detail} (kernel `{}`)", kernel.name),
    };
    if kernel
        .params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Scalar { .. }))
    {
        return Err(decline(
            "a scalar parameter beside an 8- or 16-bit integer buffer is not lowered in HLSL"
                .to_string(),
        ));
    }
    let dialect = HlslKernel {
        index64: has_index64(kernel),
        packed: has_8bit(narrow),
        ..HlslKernel::default()
    };
    vulkane_kernel_text::lower_kernel(&dialect, kernel)
}

/// Lower a 32-bit integer kernel with 64-bit index locals, or `None` for one this arm does not take: the caller then
/// keeps `fishstringer-slang-emit`'s decline.
pub(crate) fn lower_index64(kernel: &KernelFn) -> Option<GeneratedKernel> {
    if kernel
        .params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Scalar { .. }))
    {
        return None;
    }
    let dialect = HlslKernel {
        index64: true,
        ..HlslKernel::default()
    };
    vulkane_kernel_text::lower_kernel(&dialect, kernel).ok()
}

/// Lower a kernel with this crate's own dialect, for a `Print` or a bindless access, or decline it by name.
pub(crate) fn lower_own(backend: &str, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
    if kernel
        .params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Scalar { .. }))
    {
        return Err(LowerError::UnsupportedKernel {
            detail: format!(
                "{backend} backend: a scalar parameter in a kernel with a `Print` or a bindless access is not lowered in HLSL (kernel `{}`)",
                kernel.name
            ),
        });
    }
    let wide = matches!(kernel.compute, ElementKind::I64 | ElementKind::U64);
    let dialect = HlslKernel {
        wide,
        signed: kernel.compute == ElementKind::I64,
        index64: has_index64(kernel),
        ..HlslKernel::default()
    };
    vulkane_kernel_text::lower_kernel(&dialect, kernel)
}

/// Lower an `I64`/`U64` kernel, or `None` for one this arm does not take (a scalar parameter, or
/// whatever the walker declines): the caller then keeps `fishstringer-slang-emit`'s decline.
pub(crate) fn lower_wide(kernel: &KernelFn) -> Option<GeneratedKernel> {
    if kernel
        .params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Scalar { .. }))
    {
        return None;
    }
    let dialect = HlslKernel {
        wide: true,
        signed: kernel.compute == ElementKind::I64,
        ..HlslKernel::default()
    };
    vulkane_kernel_text::lower_kernel(&dialect, kernel).ok()
}

/// The HLSL type of a 64-bit integer element.
fn long_ty(elem: ElementKind) -> Option<&'static str> {
    match elem {
        ElementKind::I64 => Some("int64_t"),
        ElementKind::U64 => Some("uint64_t"),
        _ => None,
    }
}

/// The width in bits of an 8- or 16-bit integer element.
fn narrow_bits(elem: ElementKind) -> Option<u32> {
    match elem {
        ElementKind::I8 | ElementKind::U8 => Some(8),
        ElementKind::I16 | ElementKind::U16 => Some(16),
        _ => None,
    }
}

fn narrow_signed(elem: ElementKind) -> bool {
    matches!(elem, ElementKind::I8 | ElementKind::I16)
}

fn axis(a: u8) -> Option<char> {
    ["x", "y", "z"]
        .get(usize::from(a))
        .and_then(|s| s.chars().next())
}

impl HlslKernel {
    /// The scalar type name.
    fn ty(self, signed: bool) -> &'static str {
        match (self.wide, signed) {
            (false, true) => "int",
            (false, false) => "uint",
            (true, true) => "int64_t",
            (true, false) => "uint64_t",
        }
    }

    /// The HLSL type of a narrow local: the 16-bit type itself, or the 32-bit type of its signedness
    /// when narrow values are packed.
    fn narrow_ty(self, elem: ElementKind) -> Option<&'static str> {
        if self.packed {
            narrow_bits(elem).map(|_| if narrow_signed(elem) { "int" } else { "uint" })
        } else {
            match elem {
                ElementKind::I16 => Some("int16_t"),
                ElementKind::U16 => Some("uint16_t"),
                _ => None,
            }
        }
    }

    fn declarations(self, layout: &Layout) -> String {
        let t = self.ty(layout.signed);
        let mut s = String::new();
        for b in &layout.buffers {
            let class = if b.role == BufferRole::Read {
                "StructuredBuffer"
            } else {
                "RWStructuredBuffer"
            };
            let bt = match self.narrow_ty(b.elem) {
                Some(_) if self.packed => "uint",
                Some(nt) => nt,
                None => t,
            };
            let _ = writeln!(
                s,
                "[[vk::binding({}, 0)]] {class}<{bt}> {};",
                b.binding, b.name
            );
        }
        for a in &layout.shared {
            let class = if a.private { "static" } else { "groupshared" };
            let _ = writeln!(s, "{class} {t} {}[{}];", a.name, a.len);
        }
        s
    }
}

impl Dialect for HlslKernel {
    fn name(&self) -> &'static str {
        "hlsl"
    }

    fn print(&self, literal: &str, args: &[String]) -> Option<String> {
        let args: String = args.iter().map(|a| format!(", {a}")).collect();
        Some(format!("printf({literal}{args});"))
    }

    fn narrow_ints(&self) -> bool {
        !self.wide
    }

    fn wide(&self) -> bool {
        self.wide
    }

    fn index64_lit(&self, v: i64, signed: bool) -> Option<String> {
        // The bit pattern as an unsigned literal, so `i64::MIN` needs no negation.
        let bits = v as u64;
        self.index64.then(|| {
            if signed {
                format!("((int64_t){bits}ull)")
            } else {
                format!("{bits}ull")
            }
        })
    }

    fn type_name(&self, t: ElementKind) -> Option<String> {
        if self.wide {
            return None;
        }
        let name = match t {
            ElementKind::I32 => "int",
            ElementKind::U32 => "uint",
            other => self
                .narrow_ty(other)
                .or_else(|| long_ty(other).filter(|_| self.index64))?,
        };
        Some(name.to_string())
    }

    fn cast_to_compute(&self, x: &str, from: ElementKind) -> Option<String> {
        let integer = matches!(
            from,
            ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
        );
        // An integer conversion in HLSL is modulo 2^N, so this wraps.
        (self.wide && integer).then(|| format!("(({})({x}))", self.ty(self.signed)))
    }

    fn convert(
        &self,
        x: &str,
        _from: ElementKind,
        to: ElementKind,
        _round: RoundMode,
    ) -> Option<String> {
        // A C-style cast between integer widths: truncating (wrapping) to 16 bits, sign-extending a
        // signed 16-bit source and zero-extending an unsigned one when widening.
        if let Some(bits) = narrow_bits(to).filter(|_| self.packed) {
            // A packed narrow value is held already extended: take the low bits and extend them.
            return Some(if narrow_signed(to) {
                let up = 32 - bits;
                format!("(((int)((uint)({x}) << {up})) >> {up})")
            } else {
                format!("(((uint)({x})) & {}u)", (1u32 << bits) - 1)
            });
        }
        let target = match to {
            ElementKind::I32 => "int",
            ElementKind::U32 => "uint",
            other => self
                .narrow_ty(other)
                .or_else(|| long_ty(other).filter(|_| self.index64))?,
        };
        Some(format!("(({target})({x}))"))
    }

    fn packed_narrow(&self) -> bool {
        self.packed
    }

    fn packed_load(
        &self,
        name: &str,
        index: &str,
        elem: ElementKind,
        _writable: bool,
    ) -> Option<String> {
        let bits = narrow_bits(elem)?;
        let per = 32 / bits;
        let word = format!("{name}[(uint)({index}) / {per}u]");
        let shift = format!("(((uint)({index}) % {per}u) * {bits}u)");
        Some(if narrow_signed(elem) {
            // Move the element to the top of the word, then shift back arithmetically.
            let up = 32 - bits;
            format!("(((int)({word} << ({up}u - {shift}))) >> {up})")
        } else {
            format!("(({word} >> {shift}) & {}u)", (1u32 << bits) - 1)
        })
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
        let bits = narrow_bits(elem)?;
        let per = 32 / bits;
        let mask = (1u32 << bits) - 1;
        let at = format!("{name}[(uint)({index}) / {per}u]");
        let shift = format!("(((uint)({index}) % {per}u) * {bits}u)");
        Some(vec![
            format!("InterlockedAnd({at}, ~({mask}u << {shift}));"),
            format!("InterlockedOr({at}, ((uint)({value}) & {mask}u) << {shift});"),
        ])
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
        let t = self.ty(signed);
        // The execution ids are entry parameters, so a function takes them too.
        let mut args = vec!["uint3 gtid".to_string(), "uint3 gid".to_string()];
        args.extend((0..params).map(|a| format!("{t} x{a}")));
        args.extend((1..results).map(|i| format!("out {t} o{i}")));
        let ret = if results > 0 { t } else { "void" };
        let mut s = format!("{ret} {name}({})\n{{\n", args.join(", "));
        for i in 0..locals {
            let _ = writeln!(s, "    {t} l{i} = {};", self.lit(0, signed));
        }
        Some(s)
    }

    fn scratch(&self, name: &str, signed: bool) -> String {
        format!("{} {name};", self.ty(signed))
    }

    fn entry_marker(&self) -> &'static str {
        "[numthreads("
    }

    fn call_prefix(&self) -> &'static [&'static str] {
        &["gtid", "gid"]
    }

    fn prologue(&self, layout: &Layout) -> String {
        let t = self.ty(layout.signed);
        let [x, y, z] = layout.block;
        let mut s =
            String::from("// Generated by vulkane-hlsl-emit (lower_kernel): do not edit.\n");
        let sixteen = !self.packed
            && layout
                .buffers
                .iter()
                .map(|b| b.elem)
                .chain(layout.local_elems.iter().copied())
                .any(|e| self.narrow_ty(e).is_some());
        if sixteen {
            s.push_str("// dxc: -enable-16bit-types\n");
        }
        s.push_str(&self.declarations(layout));
        let _ = writeln!(s, "[numthreads({x}, {y}, {z})]");
        let _ = writeln!(
            s,
            "void {}(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)\n{{",
            layout.name
        );
        for i in 0..layout.locals {
            if let Some(nt) = layout
                .local_elems
                .get(i)
                .copied()
                .and_then(|e| self.narrow_ty(e))
            {
                let _ = writeln!(s, "    {nt} l{i} = ({nt})0;");
            } else if let Some(lt) = layout
                .local_elems
                .get(i)
                .copied()
                .and_then(long_ty)
                .filter(|_| self.index64)
            {
                let _ = writeln!(s, "    {lt} l{i} = ({lt})0;");
            } else {
                let _ = writeln!(s, "    {t} l{i} = {};", self.lit(0, layout.signed));
            }
        }
        s
    }

    fn epilogue(&self) -> &'static str {
        "}\n"
    }

    fn lit(&self, v: i64, signed: bool) -> String {
        if self.wide {
            return match (signed, v) {
                (true, i64::MIN) => "(-9223372036854775807ll - 1ll)".to_string(),
                (true, ..=-1) => format!("({v}ll)"),
                (true, _) => format!("{v}ll"),
                (false, _) => format!("{v}ull"),
            };
        }
        match (signed, v) {
            (true, i64::MIN..=-2_147_483_648) => "(-2147483647 - 1)".to_string(),
            (true, ..=-1) => format!("({v})"),
            (true, _) => v.to_string(),
            (false, _) => format!("{v}u"),
        }
    }

    fn bitcast(&self, x: &str, from: ElementKind, to: ElementKind) -> Option<String> {
        use ElementKind::{I32, U32};
        // Float kernels are declined here, so only the two integers pun.
        let f = match (from, to) {
            (I32, U32) => "asuint",
            (U32, I32) => "asint",
            _ => return None,
        };
        Some(format!("{f}({x})"))
    }

    fn raw_index(&self, byte_offset: &str) -> Option<String> {
        Some(format!("(({byte_offset}) >> 2)"))
    }

    fn index(&self, name: &str, idx: &str, _is_buffer: bool) -> String {
        // A 64-bit index is narrowed: every in-range index fits in 32 bits.
        if self.wide || self.index64 {
            format!("{name}[(int)({idx})]")
        } else {
            format!("{name}[{idx}]")
        }
    }

    fn exec(&self, id: ExecId, signed: bool) -> Option<String> {
        let (var, a) = match id {
            ExecId::ThreadIdx(a) => ("gtid", a),
            ExecId::BlockIdx(a) => ("gid", a),
            _ => return None,
        };
        let v = format!("{var}.{}", axis(a)?);
        // A wide kernel keeps an execution id the `uint` the IR types it as.
        Some(if signed && !self.wide {
            format!("((int){v})")
        } else {
            v
        })
    }

    fn binary(&self, op: BinaryOp, a: &str, b: &str, signed: bool) -> Option<String> {
        if let Some(sym) = operator(COMPARISONS, op) {
            let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
            return Some(format!("({a} {sym} {b} ? {one} : {zero})"));
        }
        if let Some(sym) = operator(BIT_OPS, op) {
            return Some(format!("({a} {sym} {b})"));
        }
        let sym = match op {
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
            _ => return None,
        };
        let mask = if self.wide { 63 } else { 31 };
        Some(format!("({a} {sym} ({b} & {}))", self.lit(mask, signed)))
    }

    fn select(&self, cond: &str, a: &str, b: &str, signed: bool) -> String {
        format!("({} ? {a} : {b})", self.truthy(cond, signed))
    }

    fn temp(&self, name: &str, rhs: &str, signed: bool) -> String {
        format!("const {} {name} = {rhs};", self.ty(signed))
    }

    fn bound(&self, name: &str, rhs: &str, signed: bool) -> String {
        self.temp(name, rhs, signed)
    }

    fn barrier(&self, scope: Scope) -> Option<String> {
        (scope == Scope::Block).then(|| "AllMemoryBarrierWithGroupSync();".to_string())
    }

    fn atomic_rmw_lines(
        &self,
        op: AtomicOp,
        elem: &str,
        value: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        if !self.wide {
            return None;
        }
        let f = match op {
            AtomicOp::Add => "InterlockedAdd",
            AtomicOp::Min => "InterlockedMin",
            AtomicOp::Max => "InterlockedMax",
            AtomicOp::And => "InterlockedAnd",
            AtomicOp::Or => "InterlockedOr",
            AtomicOp::Xor => "InterlockedXor",
            AtomicOp::Exchange => "InterlockedExchange",
            _ => return None,
        };
        Some(vec![match dest {
            Some(l) => format!("{f}({elem}, {value}, {l});"),
            // `InterlockedExchange` has no form without the old value.
            None if op == AtomicOp::Exchange => {
                format!("{{ {} o; {f}({elem}, {value}, o); }}", self.ty(self.signed))
            }
            None => format!("{f}({elem}, {value});"),
        }])
    }

    fn atomic_cas_lines(
        &self,
        elem: &str,
        expected: &str,
        desired: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        self.wide.then(|| {
            vec![match dest {
                Some(l) => {
                    format!("InterlockedCompareExchange({elem}, {expected}, {desired}, {l});")
                }
                None => format!("InterlockedCompareStore({elem}, {expected}, {desired});"),
            }]
        })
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
        // `InterlockedCompareExchange` has no order operand: relaxed/relaxed only.
        if order != MemoryOrder::Relaxed || failure != MemoryOrder::Relaxed {
            return None;
        }
        let ty = self.ty(signed);
        let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
        let mut lines = vec![
            "{".to_string(),
            format!("    const {ty} cas_x = {expected};"),
            format!("    {ty} cas_o;"),
            format!("    InterlockedCompareExchange({elem}, cas_x, {desired}, cas_o);"),
        ];
        if let Some(l) = old {
            lines.push(format!("    {l} = cas_o;"));
        }
        lines.push(format!("    {stored} = (cas_o == cas_x ? {one} : {zero});"));
        lines.push("}".to_string());
        Some(lines)
    }

    fn fence(&self, scope: Scope, _order: MemoryOrder) -> Option<String> {
        match scope {
            Scope::Block => Some("GroupMemoryBarrier();".to_string()),
            Scope::Device => Some("DeviceMemoryBarrier();".to_string()),
            _ => None,
        }
    }
}
