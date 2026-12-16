// SPDX-License-Identifier: MIT OR Apache-2.0
//! The MSL spellings the shared walker asks for.

use std::cell::Cell;
use std::fmt::Write;

use unpopped::backend::VectorOp;
use unpopped::exec::{ExecId, Scope};
use unpopped::ir::{ArithOp, BinaryOp, ReduceOp, RoundMode, UnaryOp};
use unpopped::kernel::{AtomicOp, BufferRole, CollectiveKind, MemoryOrder, ShuffleMode, VoteKind};
use unpopped::kernel_interface::ParamsBlock;
use unpopped_vocab::ElementKind;
use vulkane_kernel_text::{BIT_OPS, COMPARISONS, Dialect, Layout, SubgroupCollective, operator};

/// The MSL backend of Unpopped: [`Backend::lower_kernel`](unpopped::backend::Backend::lower_kernel) is the entry point.
#[derive(Copy, Clone, Debug, Default)]
pub struct Msl;

/// The built-in ids a kernel body read (`BlockDim` and `GridDim` never reach the dialect: the walker folds them to launch
/// constants), so the signature declares exactly those (a bit per id). The walker lowers the
/// body before it asks for the prologue, so a spelling asked for here is known by then.
#[derive(Debug, Default)]
pub(crate) struct Ids(Cell<u8>);

const LANE: u8 = 1;
const SUBGROUP: u8 = 2;
const SIZE: u8 = 4;

impl Ids {
    /// The spelling of an execution id (marking it for the signature), or `None` when MSL has none.
    pub(crate) fn exec(&self, id: ExecId, signed: bool) -> Option<String> {
        let (bit, name) = match id {
            ExecId::ThreadIdx(a) => (0, format!("tid.{}", axis(a)?)),
            ExecId::BlockIdx(a) => (0, format!("gid.{}", axis(a)?)),
            ExecId::LaneId => (LANE, "lane".to_string()),
            ExecId::SubgroupId => (SUBGROUP, "sgid".to_string()),
            ExecId::SubgroupSize => (SIZE, "sgsize".to_string()),
            _ => return None,
        };
        self.0.set(self.0.get() | bit);
        Some(if signed {
            format!("((int){name})")
        } else {
            name
        })
    }

    /// The extra signature parameters (each preceded by `,`) for the ids the body read.
    pub(crate) fn params(&self) -> String {
        let used = self.0.get();
        let mut s = String::new();
        for (bit, decl) in [
            (LANE, "uint lane [[thread_index_in_simdgroup]]"),
            (SUBGROUP, "uint sgid [[simdgroup_index_in_threadgroup]]"),
            (SIZE, "uint sgsize [[threads_per_simdgroup]]"),
        ] {
            if used & bit != 0 {
                let _ = write!(s, ",\n    {decl}");
            }
        }
        s
    }
}

/// The MSL dialect of [`vulkane_kernel_text::lower_kernel`] for `I32`/`U32` kernels, and (`wide`) `I64`/`U64` ones.
#[derive(Debug, Default)]
pub(crate) struct IntKernel {
    /// The built-in ids the body read.
    pub(crate) ids: Ids,
    /// Whether every integer spelling is 64 bits (`long`/`ulong`); an execution id stays `uint` and is cast.
    pub(crate) wide: bool,
    /// Whether the compute dtype is signed (what `cast_to_compute` converts to).
    pub(crate) signed: bool,
    /// The params block of a viewed kernel.
    pub(crate) params: Option<ParamsBlock>,
    /// Whether a 32-bit integer kernel has a 64-bit local (an element index).
    pub(crate) index64: bool,
    /// The lane count of each local of a kernel kept as native vectors; empty otherwise.
    pub(crate) lanes: Vec<u8>,
}

/// The Metal type of a 64-bit integer element.
fn long_ty(elem: ElementKind) -> Option<&'static str> {
    match elem {
        ElementKind::I64 => Some("long"),
        ElementKind::U64 => Some("ulong"),
        _ => None,
    }
}

fn ty(signed: bool) -> &'static str {
    if signed { "int" } else { "uint" }
}

/// The compute type: 32 or (`wide`) 64 bits.
fn cty(wide: bool, signed: bool) -> &'static str {
    match (wide, signed) {
        (false, s) => ty(s),
        (true, true) => "long",
        (true, false) => "ulong",
    }
}

/// The params struct of a viewed kernel. C layout puts each `long` at the next multiple of 8, as the interface states.
pub(crate) fn params_struct(p: &ParamsBlock) -> String {
    let mut s = String::from("struct Params {\n");
    for f in &p.fields {
        let t = match f.ty {
            ElementKind::I64 => "long",
            ElementKind::I32 => "int",
            _ => "uint",
        };
        let _ = writeln!(s, "    {t} {};", f.name);
    }
    s.push_str("};\n");
    s
}

/// `base + sum(coord_d * stride_d)` of viewed buffer `buffer`, in `long`.
pub(crate) fn view_offset(buffer: u32, coords: &[String]) -> String {
    let mut at = format!("params.b{buffer}_base");
    for (d, c) in coords.iter().enumerate() {
        let _ = write!(at, " + (long)({c}) * params.b{buffer}_stride{d}");
    }
    at
}

/// The Metal type of an 8- or 16-bit integer element (Metal has all four natively).
fn narrow_ty(elem: ElementKind) -> Option<&'static str> {
    match elem {
        ElementKind::I8 => Some("char"),
        ElementKind::U8 => Some("uchar"),
        ElementKind::I16 => Some("short"),
        ElementKind::U16 => Some("ushort"),
        _ => None,
    }
}

/// The Metal type of a buffer or array element: `atomic_int`/`atomic_uint` when the kernel applies
/// an atomic to it (Metal atomics act on atomic types in `device` or `threadgroup` memory only).
fn elem_ty(wide: bool, signed: bool, atomic: bool) -> &'static str {
    match (atomic, wide, signed) {
        (false, w, s) => cty(w, s),
        (true, false, true) => "atomic_int",
        (true, false, false) => "atomic_uint",
        // Metal has `atomic_ulong` and no signed 64-bit atomic type: `lower_kernel` declines a signed wide atomic by name.
        (true, true, _) => "atomic_ulong",
    }
}

/// `x`, `y` or `z`.
pub(crate) fn axis(a: u8) -> Option<char> {
    ["x", "y", "z"]
        .get(usize::from(a))
        .and_then(|s| s.chars().next())
}

/// The workgroup-and-buffer barrier, at block scope only.
pub(crate) fn barrier(scope: Scope) -> Option<String> {
    let call = match scope {
        Scope::Block => "threadgroup_barrier",
        Scope::Subgroup => "simdgroup_barrier",
        _ => return None,
    };
    Some(format!(
        "{call}(mem_flags::mem_threadgroup | mem_flags::mem_device);"
    ))
}

/// A fence at block or device scope; every order collapses to `memory_order_seq_cst`.
pub(crate) fn fence(scope: Scope, _order: MemoryOrder) -> Option<String> {
    let (flags, thread_scope) = match scope {
        Scope::Block => ("mem_threadgroup", "thread_scope_threadgroup"),
        Scope::Device => ("mem_device", "thread_scope_device"),
        _ => return None,
    };
    Some(format!(
        "atomic_thread_fence(mem_flags::{flags}, memory_order_seq_cst, {thread_scope});"
    ))
}

impl IntKernel {
    /// The MSL expression of one ruled subgroup collective (board 506 "A", narrowed), or the reason it has no exact spelling.
    ///
    /// Spelled from the Metal Shading Language Specification 4.1, section 6.10.2 (Tables 6.14 and 6.15; read from the PDF on
    /// 2026-11-26): the `simd_*` functions act on the ACTIVE threads, and the checker (`check_kernel`, unpopped 0.59.1 and later) admits
    /// only uniform placements. `simd_shuffle_up` and `simd_shuffle_down` "doesn't modify the lower/upper delta lanes of data because
    /// it doesn't wrap", which is the IR's own-value edge rule, so they need no select; `simd_shuffle_xor` states no result when
    /// `lane ^ mask` is outside the SIMD-group, so it is spelled with an explicit in-range `select` (a function, which evaluates both
    /// operands, so the shuffle stays under uniform control); `simd_shuffle` needs a valid lane, so the IR's `Idx` (`operand mod n`)
    /// gets an explicit modulo; `simd_broadcast` is undefined unless its lane is valid and uniform, so it takes a constant below the
    /// launch's stated minimum subgroup size. `Ballot` is declined until the `simd_vote` conversion is measured on a device.
    fn spell_subgroup_collective(&self, c: &SubgroupCollective<'_>) -> Result<String, String> {
        let v = &c.value;
        let lane = |ids: &Ids| ids.exec(ExecId::LaneId, false).unwrap_or_default();
        let size = |ids: &Ids| ids.exec(ExecId::SubgroupSize, false).unwrap_or_default();
        match c.kind {
            CollectiveKind::Reduce(op) => {
                let f = match op {
                    ReduceOp::Sum => "simd_sum",
                    ReduceOp::Prod => "simd_product",
                    ReduceOp::Max => "simd_max",
                    ReduceOp::Min => "simd_min",
                    ReduceOp::And => "simd_and",
                    ReduceOp::Or => "simd_or",
                    ReduceOp::Xor => "simd_xor",
                    other => {
                        return Err(format!("the reduction {other:?} has no MSL SIMD-group function"));
                    }
                };
                Ok(format!("{f}({v})"))
            }
            CollectiveKind::Vote(kind) => match kind {
                VoteKind::All => Ok(format!("(simd_all({v} != 0u) ? 1u : 0u)")),
                VoteKind::Any => Ok(format!("(simd_any({v} != 0u) ? 1u : 0u)")),
                VoteKind::Ballot => Err(
                    "a Ballot is declined until the `simd_vote` to 32-bit mask conversion is measured on a device (MSL 4.1 6.10.2 returns a `simd_vote` wrapper)"
                        .to_string(),
                ),
                other => Err(format!("the vote {other:?} has no MSL SIMD-group function")),
            },
            CollectiveKind::Broadcast { .. } => {
                let (Some(k), Some((min, _))) = (c.operand_const, c.subgroup) else {
                    return Err(
                        "a Broadcast lane must be a constant below the launch's stated subgroup size (MSL: `simd_broadcast` is undefined unless the lane is valid and the same for every thread)"
                            .to_string(),
                    );
                };
                if k < 0 || k >= i64::from(min) {
                    return Err(format!(
                        "the Broadcast lane {k} is outside the launch's stated minimum subgroup size {min}"
                    ));
                }
                Ok(format!("simd_broadcast({v}, (ushort){k})"))
            }
            CollectiveKind::Shuffle { mode, .. } => match mode {
                ShuffleMode::Idx => {
                    let op = c.operand.as_deref().unwrap_or("0u");
                    let n = size(&self.ids);
                    // The IR reads lane `operand mod n` (Euclidean); `simd_shuffle` needs a valid lane id.
                    let id = if c.signed {
                        format!("(((({op}) % (int){n}) + (int){n}) % (int){n})")
                    } else {
                        format!("(({op}) % {n})")
                    };
                    Ok(format!("simd_shuffle({v}, (ushort){id})"))
                }
                ShuffleMode::Up | ShuffleMode::Down | ShuffleMode::Xor => {
                    let (Some(k), Some((min, _))) = (c.operand_const, c.subgroup) else {
                        return Err(
                            "a shuffle up, down or xor needs a CONSTANT delta or mask (MSL: the same for every thread) and a launch that states a subgroup size to bound it"
                                .to_string(),
                        );
                    };
                    if k < 0 || k >= i64::from(min) {
                        return Err(format!(
                            "the delta or mask {k} is outside the launch's stated minimum subgroup size {min} (the specification states no result beyond the SIMD-group)"
                        ));
                    }
                    Ok(match mode {
                        ShuffleMode::Up => format!("simd_shuffle_up({v}, (ushort){k})"),
                        ShuffleMode::Down => format!("simd_shuffle_down({v}, (ushort){k})"),
                        _ => {
                            let (l, n) = (lane(&self.ids), size(&self.ids));
                            format!(
                                "select({v}, simd_shuffle_xor({v}, (ushort){k}), (({l} ^ {k}u) < {n}))"
                            )
                        }
                    })
                }
                other => Err(format!("the shuffle mode {other:?} has no MSL SIMD-group function")),
            },
            other => Err(format!("the collective {other:?} has no MSL SIMD-group function")),
        }
    }
}

/// The element index of a byte offset into 4-byte elements.
pub(crate) fn raw_index(byte_offset: &str) -> String {
    format!("(({byte_offset}) >> 2)")
}

/// A type pun between two of `int`, `uint` and `float`: `as_type` keeps the bits.
pub(crate) fn bitcast(x: &str, from: ElementKind, to: ElementKind) -> Option<String> {
    use ElementKind::{F32, I32, U32};
    let t = match (from, to) {
        (I32 | F32, U32) => "uint",
        (U32 | F32, I32) => "int",
        (I32 | U32, F32) => "float",
        _ => return None,
    };
    Some(format!("as_type<{t}>({x})"))
}

impl Dialect for IntKernel {
    fn name(&self) -> &'static str {
        "msl"
    }

    fn subgroup_collectives(&self) -> bool {
        true
    }

    fn subgroup_collective(&self, c: &SubgroupCollective<'_>) -> Result<String, String> {
        self.spell_subgroup_collective(c)
    }

    fn narrow_ints(&self) -> bool {
        true
    }

    fn wide(&self) -> bool {
        self.wide
    }

    fn index64_lit(&self, v: i64, signed: bool) -> Option<String> {
        // The bit pattern as an unsigned literal, so `i64::MIN` needs no negation.
        let bits = v as u64;
        self.index64.then(|| {
            if signed {
                format!("((long){bits}ul)")
            } else {
                format!("{bits}ul")
            }
        })
    }

    fn raw_index(&self, byte_offset: &str) -> Option<String> {
        Some(raw_index(byte_offset))
    }

    fn bitcast(&self, x: &str, from: ElementKind, to: ElementKind) -> Option<String> {
        bitcast(x, from, to)
    }

    fn view_offset(&self, buffer: u32, coords: &[String]) -> Option<String> {
        self.params.as_ref().map(|_| view_offset(buffer, coords))
    }

    fn scalar_param(&self, param: usize) -> Option<String> {
        self.params.as_ref().map(|_| format!("params.p{param}"))
    }

    /// The names a 32-bit kernel's typed temporaries take; a 64-bit kernel's are spelled by [`Self::temp`].
    fn type_name(&self, t: ElementKind) -> Option<String> {
        let name = match t {
            ElementKind::I32 => "int",
            ElementKind::U32 => "uint",
            other => narrow_ty(other).or_else(|| long_ty(other).filter(|_| self.index64))?,
        };
        (!self.wide).then(|| name.to_string())
    }

    /// An integer converted (wrapping) to the 64-bit compute type: a C-style cast.
    fn cast_to_compute(&self, x: &str, from: ElementKind) -> Option<String> {
        let integer = matches!(
            from,
            ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
        );
        integer.then(|| format!("(({})({x}))", cty(self.wide, self.signed)))
    }

    /// A C-style cast between integer widths: modular when narrowing (Metal is C++ based; the result of narrowing a
    /// signed value is implementation-defined before C++20 and two's complement in practice, not compiled here),
    /// sign-extending a signed narrow source and zero-extending an unsigned one when widening.
    fn convert(
        &self,
        x: &str,
        _from: ElementKind,
        to: ElementKind,
        _round: RoundMode,
    ) -> Option<String> {
        let target = match to {
            ElementKind::I32 => "int",
            ElementKind::U32 => "uint",
            other => narrow_ty(other).or_else(|| long_ty(other).filter(|_| self.index64))?,
        };
        Some(format!("(({target})({x}))"))
    }

    fn function(
        &self,
        name: &str,
        params: usize,
        results: usize,
        locals: usize,
        signed: bool,
        buffers: &[String],
    ) -> Option<String> {
        let t = cty(self.wide, signed);
        // The entry's builtins and buffers are its parameters, so a function takes them too.
        let mut args = vec!["uint3 tid".to_string(), "uint3 gid".to_string()];
        args.extend_from_slice(buffers);
        args.extend((0..params).map(|a| format!("{t} x{a}")));
        args.extend((1..results).map(|i| format!("thread {t}& o{i}")));
        let ret = if results > 0 { t } else { "void" };
        let mut s = format!("{ret} {name}({})\n{{\n", args.join(", "));
        for i in 0..locals {
            let _ = writeln!(s, "    {t} l{i} = {};", self.lit(0, signed));
        }
        Some(s)
    }

    fn array_argument(&self, name: &str, private: bool, signed: bool) -> Option<String> {
        let space = if private { "thread" } else { "threadgroup" };
        Some(format!(
            "{space} {}* {name}",
            elem_ty(self.wide, signed, false)
        ))
    }
    fn buffer_argument(&self, name: &str, read_only: bool, signed: bool) -> Option<String> {
        let access = if read_only { "const " } else { "" };
        Some(format!("device {access}{}* {name}", cty(self.wide, signed)))
    }

    fn atomic_array_argument(&self, name: &str, signed: bool) -> Option<String> {
        // A private array holds no atomic (the walker refuses one), so the space is `threadgroup`.
        Some(format!(
            "threadgroup {}* {name}",
            elem_ty(self.wide, signed, true)
        ))
    }

    fn atomic_buffer_argument(&self, name: &str, signed: bool) -> Option<String> {
        Some(format!(
            "device {}* {name}",
            elem_ty(self.wide, signed, true)
        ))
    }

    fn int_bits(&self, op: UnaryOp, x: &str, signed: bool) -> Option<String> {
        let f = match op {
            UnaryOp::Popc => "popcount",
            UnaryOp::Brev => "reverse_bits",
            _ => return None,
        };
        // MSL defines these on "x", not on its bit pattern, so a signed operand goes through `uint` and back.
        Some(if signed {
            format!("as_type<int>({f}(as_type<uint>({x})))")
        } else {
            format!("{f}({x})")
        })
    }

    fn scratch(&self, name: &str, signed: bool) -> String {
        format!("{} {name};", cty(self.wide, signed))
    }

    fn entry_marker(&self) -> &'static str {
        "kernel void "
    }

    fn call_prefix(&self) -> &'static [&'static str] {
        &["tid", "gid"]
    }

    fn prologue(&self, layout: &Layout) -> String {
        let t = cty(self.wide, layout.signed);
        let mut s = String::from(
            "// Generated by vulkane-msl-emit (lower_kernel): do not edit.\n#include <metal_stdlib>\nusing namespace metal;\n",
        );
        let [x, y, z] = layout.block;
        let _ = writeln!(s, "// threadsPerThreadgroup: {x} x {y} x {z}");
        if let Some(p) = &self.params {
            s.push_str(&params_struct(p));
        }
        let _ = writeln!(s, "kernel void {}(", layout.name);
        for b in &layout.buffers {
            let access = if b.role == BufferRole::Read {
                "const "
            } else {
                ""
            };
            let _ = writeln!(
                s,
                "    device {access}{}* {} [[buffer({})]],",
                narrow_ty(b.elem).unwrap_or_else(|| elem_ty(self.wide, layout.signed, b.atomic)),
                b.name,
                b.binding
            );
        }
        if self.params.is_some() {
            let _ = writeln!(
                s,
                "    constant Params& params [[buffer({})]],",
                layout.buffers.len()
            );
        }
        s.push_str("    uint3 tid [[thread_position_in_threadgroup]],\n");
        s.push_str("    uint3 gid [[threadgroup_position_in_grid]]");
        s.push_str(&self.ids.params());
        s.push_str(")\n{\n");
        for a in &layout.shared {
            let class = if a.private { "" } else { "threadgroup " };
            let _ = writeln!(
                s,
                "    {class}{} {}[{}];",
                elem_ty(self.wide, layout.signed, a.atomic && !a.private),
                a.name,
                a.len
            );
        }
        for i in 0..layout.locals {
            if let Some(n) = self.lanes.get(i).filter(|n| **n > 1) {
                let v = ty(layout.signed);
                let _ = writeln!(s, "    {v}{n} l{i} = {v}{n}(0);");
            } else if let Some(nt) = layout.local_elems.get(i).copied().and_then(narrow_ty) {
                let _ = writeln!(s, "    {nt} l{i} = ({nt})0;");
            } else if let Some(lt) = layout
                .local_elems
                .get(i)
                .copied()
                .and_then(long_ty)
                .filter(|_| self.index64)
            {
                let _ = writeln!(s, "    {lt} l{i} = ({lt})0;");
            } else if let Some(e) = layout.local_elems.get(i).filter(|e| {
                // A type pun's value is held at its own type: in a float or other-signedness local it would be
                // converted, not reinterpreted.
                let int = matches!(e, ElementKind::I32 | ElementKind::U32);
                self.params.is_some() || (int && !self.wide)
            }) {
                // A viewed kernel's counters and extents keep their own signedness.
                let signed = *e == ElementKind::I32;
                let _ = writeln!(s, "    {} l{i} = {};", ty(signed), self.lit(0, signed));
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
                (true, i64::MIN) => "(-9223372036854775807l - 1l)".to_string(),
                (true, ..=-1) => format!("({v}l)"),
                (true, _) => format!("{v}l"),
                (false, _) => format!("{v}ul"),
            };
        }
        match (signed, v) {
            (true, i64::MIN..=-2_147_483_648) => "(-2147483647 - 1)".to_string(),
            (true, ..=-1) => format!("({v})"),
            (true, _) => v.to_string(),
            (false, _) => format!("{v}u"),
        }
    }

    fn index(&self, name: &str, idx: &str, _is_buffer: bool) -> String {
        format!("{name}[{idx}]")
    }

    fn exec(&self, id: ExecId, signed: bool) -> Option<String> {
        self.ids.exec(id, signed)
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
            BinaryOp::Min if !self.wide => return Some(format!("min({a}, {b})")),
            BinaryOp::Max if !self.wide => return Some(format!("max({a}, {b})")),
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
            _ => return None,
        };
        let mask = if self.wide { 63 } else { 31 };
        Some(format!("({a} {sym} ({b} & {}))", self.lit(mask, signed)))
    }

    /// `+ - *` wrap; `Div` is total (integer-division ruling, `int-div-shift-semantics.md`): a zero divisor gives the
    /// dividend and signed `MIN / -1` gives `MIN`, where C++ (and so Metal) leaves both undefined.
    fn arith(&self, op: ArithOp, a: &str, b: &str) -> Option<String> {
        let sym = match op {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            ArithOp::Div => {
                let zero = self.lit(0, self.signed);
                return Some(if self.signed {
                    let min = self.lit(
                        if self.wide {
                            i64::MIN
                        } else {
                            i64::from(i32::MIN)
                        },
                        true,
                    );
                    let neg1 = self.lit(-1, true);
                    format!(
                        "({b} == {zero} ? {a} : ({a} == {min} && {b} == {neg1} ? {a} : {a} / {b}))"
                    )
                } else {
                    format!("({b} == {zero} ? {a} : {a} / {b})")
                });
            }
            _ => return None,
        };
        Some(format!("({a} {sym} {b})"))
    }

    fn native_vectors(&self) -> bool {
        !(self.wide || self.index64 || self.params.is_some())
    }

    fn vector(&self, op: VectorOp, lanes: u8, args: &[String], signed: bool) -> Option<String> {
        Some(match (op, args) {
            (VectorOp::Pack, _) => format!("{}{lanes}({})", ty(signed), args.join(", ")),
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
        format!("({} ? {a} : {b})", self.truthy(cond, signed))
    }

    fn temp(&self, name: &str, rhs: &str, signed: bool) -> String {
        format!("const {} {name} = {rhs};", cty(self.wide, signed))
    }

    fn bound(&self, name: &str, rhs: &str, signed: bool) -> String {
        self.temp(name, rhs, signed)
    }

    fn barrier(&self, scope: Scope) -> Option<String> {
        barrier(scope)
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
        // Metal's atomics take `memory_order_relaxed` only, so any other order is declined by name rather than spelled.
        if order != MemoryOrder::Relaxed || failure != MemoryOrder::Relaxed {
            return None;
        }
        let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
        let mut lines = vec![
            "{".to_string(),
            format!("    auto cas_e = {expected};"),
            format!("    const auto cas_d = {desired};"),
            format!(
                "    const bool cas_ok = atomic_compare_exchange_weak_explicit(&{elem}, &cas_e, cas_d, memory_order_relaxed, memory_order_relaxed);"
            ),
        ];
        if let Some(l) = old {
            lines.push(format!("    {l} = cas_e;"));
        }
        lines.push(format!("    {stored} = (cas_ok ? {one} : {zero});"));
        lines.push("}".to_string());
        Some(lines)
    }

    fn fence(&self, scope: Scope, order: MemoryOrder) -> Option<String> {
        fence(scope, order)
    }

    fn typed_atomics(&self) -> bool {
        true
    }

    /// Metal atomics act on `device` and `threadgroup` memory; a subgroup or cluster scope has no form.
    fn atomic_scope_ok(&self, scope: Scope) -> bool {
        matches!(scope, Scope::Block | Scope::Device)
    }

    fn atomic_load(&self, elem: &str) -> Option<String> {
        Some(format!(
            "atomic_load_explicit(&{elem}, memory_order_relaxed)"
        ))
    }

    fn atomic_store(&self, elem: &str, value: &str) -> Option<String> {
        Some(format!(
            "atomic_store_explicit(&{elem}, {value}, memory_order_relaxed);"
        ))
    }

    fn atomic_rmw(&self, op: AtomicOp, elem: &str, value: &str) -> Option<String> {
        let f = match op {
            AtomicOp::Add => "atomic_fetch_add_explicit",
            AtomicOp::Min => "atomic_fetch_min_explicit",
            AtomicOp::Max => "atomic_fetch_max_explicit",
            AtomicOp::And => "atomic_fetch_and_explicit",
            AtomicOp::Or => "atomic_fetch_or_explicit",
            AtomicOp::Xor => "atomic_fetch_xor_explicit",
            AtomicOp::Exchange => "atomic_exchange_explicit",
            _ => return None,
        };
        Some(format!("{f}(&{elem}, {value}, memory_order_relaxed)"))
    }

    /// Metal has only `atomic_compare_exchange_weak_explicit`, which may fail with the element equal to
    /// `expected` (spuriously) and then writes the value it saw to `expected`. The IR's compare-exchange
    /// (the old value tells whether it swapped) cannot express a spurious failure, so the exchange is
    /// retried while the value seen still equals the original `expected`.
    fn atomic_cas_lines(
        &self,
        elem: &str,
        expected: &str,
        desired: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        let mut lines = vec![
            "{".to_string(),
            format!("    const auto cas_x = {expected};"),
            "    auto cas_e = cas_x;".to_string(),
            format!("    const auto cas_d = {desired};"),
            format!(
                "    while (!atomic_compare_exchange_weak_explicit(&{elem}, &cas_e, cas_d, memory_order_relaxed, memory_order_relaxed) && cas_e == cas_x) {{}}"
            ),
        ];
        if let Some(l) = dest {
            lines.push(format!("    {l} = cas_e;"));
        }
        lines.push("}".to_string());
        Some(lines)
    }
}
