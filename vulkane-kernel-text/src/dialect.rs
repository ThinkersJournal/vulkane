// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a target language supplies to the walker.

use unpopped::backend::VectorOp;
use unpopped::exec::{ExecId, Scope};
use unpopped::ir::{ArithOp, BinaryOp, RoundMode, UnaryOp};
use unpopped::kernel::{AtomicOp, BufferRole, CollectiveKind, MemoryOrder};
use unpopped_vocab::ElementKind;

/// The comparisons both dialects spell with the same operator text; each gives `1` or `0` in the dtype.
pub const COMPARISONS: &[(BinaryOp, &str)] = &[
    (BinaryOp::CmpEq, "=="),
    (BinaryOp::CmpNe, "!="),
    (BinaryOp::CmpLt, "<"),
    (BinaryOp::CmpLe, "<="),
    (BinaryOp::CmpGt, ">"),
    (BinaryOp::CmpGe, ">="),
];

/// The bitwise operators both dialects spell with the same operator text.
pub const BIT_OPS: &[(BinaryOp, &str)] = &[
    (BinaryOp::BitAnd, "&"),
    (BinaryOp::BitOr, "|"),
    (BinaryOp::BitXor, "^"),
];

/// The operator text `op` has in `table`, if any.
#[must_use]
pub fn operator(table: &[(BinaryOp, &'static str)], op: BinaryOp) -> Option<&'static str> {
    table.iter().find(|(o, _)| *o == op).map(|(_, s)| *s)
}

/// A buffer or shared array the prologue declares.
#[derive(Clone, Debug)]
pub struct Decl {
    /// The identifier the body uses (`b0`, `a0`).
    pub name: String,
    /// The binding slot of a buffer; unused for a shared array.
    pub binding: u32,
    /// The access of a buffer; `ReadWrite` for a shared array.
    pub role: BufferRole,
    /// The element type: the compute dtype, except in a float kernel, whose buffers may also hold
    /// the other float width and the 32-bit integers a `Cast` converts.
    pub elem: ElementKind,
    /// The element count of a shared array; `0` for a buffer.
    pub len: u32,
    /// `true` for a per-thread (`Private`) array, `false` for a buffer or a workgroup array.
    pub private: bool,
    /// `true` when the dialect types atomics ([`Dialect::typed_atomics`]) and the kernel applies an
    /// atomic to this buffer or array: every access to it is then an atomic one.
    pub atomic: bool,
    /// For a scalar parameter lowered as a specialization constant (`SpecId` = `binding`): the local
    /// that reads it. `None` for a buffer or an array.
    pub spec_local: Option<u32>,
    /// For an array whose extent is a scalar parameter: the identifier of that specialization
    /// constant (`len` is then `0`).
    pub len_spec: Option<String>,
}

/// Everything the prologue needs.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The kernel's name.
    pub name: String,
    /// `true` for an `I32` kernel, `false` for `U32`.
    pub signed: bool,
    /// The workgroup size.
    pub block: [u32; 3],
    /// The storage buffers, in parameter order.
    pub buffers: Vec<Decl>,
    /// The workgroup and per-thread arrays, in allocation order (`Decl::private` tells them apart).
    pub shared: Vec<Decl>,
    /// The `(local, constant identifier)` of each scalar parameter lowered as a specialization
    /// constant; the local starts at its value instead of zero.
    pub spec_locals: Vec<(u32, String)>,
    /// How many locals the body declares (`l0..`).
    pub locals: usize,
    /// The element type of each local (the compute dtype, except in a float kernel).
    pub local_elems: Vec<ElementKind>,
    /// The widths (16/32/64) at which the body does a rounding float conversion, so the module must
    /// declare the round-to-nearest-even mode there.
    pub rte: Vec<u32>,
    /// Whether any statement is a subgroup barrier or fence (a GLSL extension line).
    pub subgroup: bool,
}

impl Layout {
    /// The specialization constant `local` starts at, when it is a scalar parameter's local.
    #[must_use]
    pub fn spec_init(&self, local: usize) -> Option<&str> {
        self.spec_locals
            .iter()
            .find(|(l, _)| usize::try_from(*l).is_ok_and(|l| l == local))
            .map(|(_, n)| n.as_str())
    }
}

/// One **subgroup collective** (board 506 "A", narrowed) for a dialect to spell: the ruled reductions, shuffles, votes and broadcasts
/// of [`crate::collective_is_ruled`]. The walker has already lowered the value and the operand to text, and the checker
/// (`check_kernel`) has already refused a collective after a lane-divergent `Return` (`CollectiveAfterReturn`) or under
/// lane-divergent control (`BarrierDivergent`).
///
/// Ruled 2026-11-26 (board 506 A).
#[derive(Clone, Debug)]
pub struct SubgroupCollective<'a> {
    /// Which collective (a ruled one).
    pub kind: &'a CollectiveKind,
    /// The text of the value every lane contributes.
    pub value: String,
    /// The element type of the value.
    pub value_elem: ElementKind,
    /// The text of the shuffle operand or the broadcast lane, when the kind has one.
    pub operand: Option<String>,
    /// The operand's value when it is a constant (`ConstInt`), else `None`.
    pub operand_const: Option<i64>,
    /// Whether the kernel's integers are signed (`I32`) rather than unsigned (`U32`).
    pub signed: bool,
    /// The launch's stated subgroup size range, `(min, max)`, when the launch states one.
    pub subgroup: Option<(u32, u32)>,
}

/// The spellings of one target language.
///
/// A method that cannot spell something returns `None` (or an `Err` text), and the walker turns that
/// into a typed decline naming it; nothing is approximated.
pub trait Dialect {
    /// The backend name used in decline texts (`glsl`, `wgsl`).
    fn name(&self) -> &'static str;
    /// Whether this dialect instance lowers 64-bit integer kernels (`I64`/`U64`). The default is no:
    /// such a kernel is then a typed decline naming the dialect. A dialect that says yes types every
    /// spelling at 64 bits and spells [`Self::cast_to_compute`]; an execution id stays the `u32` the IR
    /// types it as, reached through a `Cast`.
    fn wide(&self) -> bool {
        false
    }
    /// A literal of `I64` (`signed`) or `U64`, for a 64-bit element index in an `I32`/`U32` kernel (ROADMAP 8h). The
    /// default is `None`: a 64-bit local in such a kernel is then a typed decline. A dialect that spells one also
    /// declares `I64`/`U64` locals, names them in [`Self::type_name`], converts to and from them in [`Self::convert`]
    /// and narrows a 64-bit index in [`Self::index`] where its language requires.
    fn index64_lit(&self, _v: i64, _signed: bool) -> Option<String> {
        None
    }
    /// The element index of a **viewed** access to buffer parameter `buffer`: `base + sum(coord_d * stride_d)` in
    /// `i64` from the params block of [`crate::view_interface`], narrowed to what [`Self::index`] takes. `None` (the
    /// default) means the dialect lowers no strided view and no free scalar parameter: both stay typed declines. A
    /// dialect that says yes declares the block and spells [`Self::scalar_param`] too.
    fn view_offset(&self, _buffer: u32, _coords: &[String]) -> Option<String> {
        None
    }
    /// The element index of a byte-addressed access (`Place::Raw`, `Place::AllocRaw`) to 4-byte elements. `None` (the
    /// default) means the dialect lowers no byte-addressed place: it stays a typed decline.
    fn raw_index(&self, _byte_offset: &str) -> Option<String> {
        None
    }
    /// The number of elements in the bound range of the buffer named `buffer`, as an `I32` expression. `None` (the
    /// default) means the dialect reads no such length, and `Sample` stays a typed decline.
    fn array_length(&self, _buffer: &str) -> Option<String> {
        None
    }
    /// A statement that prints `args` under the quoted format string `literal` ([`crate::print_literal`]). `None` (the
    /// default) means the language has no device print, and `Print` stays a typed decline.
    fn print(&self, _literal: &str, _args: &[String]) -> Option<String> {
        None
    }
    /// The 32 bits of `x`, of type `from`, read as `to` (two different types of `I32`, `U32` and `F32`): a type pun
    /// through a byte-addressed place (ROADMAP 8h). `None` (the default) means the dialect lowers no such pun: it
    /// stays a typed decline. A dialect that spells `I32` and `U32` also gets `I32`/`U32` kernels a local of the
    /// other signedness to hold the value.
    fn bitcast(&self, _x: &str, _from: ElementKind, _to: ElementKind) -> Option<String> {
        None
    }
    /// The value of the scalar parameter `param`, read from that params block.
    fn scalar_param(&self, _param: usize) -> Option<String> {
        None
    }
    /// The value of field `field` of the struct parameter `param`, read from that params block (`p<param>_<field>`).
    fn struct_field_param(&self, param: usize, field: usize) -> Option<String> {
        self.scalar_param(param).map(|s| format!("{s}_{field}"))
    }
    /// Why this dialect cannot lower a float kernel at all, named in the decline of one (`None`: no
    /// reason beyond the generic one). Only asked of a dialect whose [`Self::float`] is false.
    fn float_refusal(&self) -> Option<&'static str> {
        None
    }
    /// Why this dialect has no 8- or 16-bit integer buffers or locals at all, named in the decline of a
    /// kernel that holds one (`None`: no reason beyond the generic one). Only asked of a dialect whose
    /// [`Self::narrow_ints`] is false.
    fn narrow_refusal(&self) -> Option<&'static str> {
        None
    }
    /// Whether an `I32`/`U32` kernel may hold `I8`/`U8`/`I16`/`U16` buffers and locals (reached by a
    /// wrapping `Cast`, spelled by [`Self::convert`]). The default is no: such a kernel is then a typed
    /// decline naming the buffer.
    fn narrow_ints(&self) -> bool {
        false
    }
    /// Whether this dialect has no 8- or 16-bit types of its own and keeps such a buffer packed in 32-bit words, its
    /// locals holding the value sign- or zero-extended (only asked when [`Self::narrow_ints`] is true). The walker then
    /// reaches a buffer element through [`Self::packed_load`] and [`Self::packed_store`], and declines a condition or a
    /// collective on a narrow value (an operator on one is refused for every dialect without an integer seam), so a
    /// value meets arithmetic only after a `Cast`.
    /// [`Self::convert`] must return a narrow result already extended. The default is no.
    fn packed_narrow(&self) -> bool {
        false
    }
    /// The value of element `index` of the packed buffer `name` of 8- or 16-bit type `elem`; `writable` says the kernel
    /// may store to it. Element `i` is the bytes at `i * size`, little-endian, as a native narrow buffer holds it.
    fn packed_load(
        &self,
        _name: &str,
        _index: &str,
        _elem: ElementKind,
        _writable: bool,
    ) -> Option<String> {
        None
    }
    /// The lines storing `value` to element `index` of the packed buffer `name`, leaving every other element of the
    /// word as it was, including one another invocation is storing to.
    fn packed_store(
        &self,
        _name: &str,
        _index: &str,
        _elem: ElementKind,
        _value: &str,
    ) -> Option<Vec<String>> {
        None
    }
    /// Whether this dialect instance lowers float kernels (`F32`, or `F64` when [`Self::double`]). The default is no: such a kernel is then a
    /// typed decline naming the dialect. A dialect that says yes spells [`Self::lit_float`],
    /// [`Self::float_unary`] and [`Self::float_minmax`], keeps every float add, subtract and multiply
    /// unfused ([`Self::temp_typed`]) and keeps an execution id the `u32` the IR types it as.
    fn float(&self) -> bool {
        false
    }
    /// Whether the float kernel this instance lowers is `F64` rather than `F32` (only asked when
    /// [`Self::float`] is true).
    fn double(&self) -> bool {
        false
    }
    /// Whether the float kernel this instance lowers is `F16` (only asked when [`Self::float`] is
    /// true): literals must then be exact halves.
    fn half(&self) -> bool {
        false
    }
    /// Whether the float kernel this instance lowers is `Bf16` (only asked when [`Self::float`] is
    /// true): literals must then be exact `bfloat`s (an `f32` whose low 16 bits are zero). The
    /// default is no, so no existing dialect changes.
    fn bfloat(&self) -> bool {
        false
    }

    /// Scalar `a * b + c` with one rounding in the compute dtype, or `None` (the default): the walker then declines
    /// `Fma` by name. A packed `Fma` arrives through [`Self::vector`].
    fn fma(&self, _a: &str, _b: &str, _c: &str) -> Option<String> {
        None
    }

    /// Whether an `F32` kernel may hold `Fp8E4M3FN` and `Fp8E5M2` buffers and locals, converted by
    /// [`Dialect::fp8_convert`].
    fn fp8(&self) -> bool {
        false
    }

    /// `x` converted between `F32` and an FP8 format (one of `from`, `to` is `F32`): to `F32` exact; from `F32` rounded
    /// to nearest even, an overflow giving the format's NaN or infinity, or with `clamp` its largest finite value.
    fn fp8_convert(
        &self,
        _x: &str,
        _from: ElementKind,
        _to: ElementKind,
        _clamp: bool,
    ) -> Option<String> {
        None
    }
    /// The value of the buffer element spelled `element`, whose declared type is `elem`: itself by default. A dialect that
    /// holds a type in a buffer as other bits (GLSL `Bf16` as `uint16_t`) converts here.
    fn buffer_read(&self, _elem: ElementKind, element: String) -> String {
        element
    }
    /// What to store into a buffer element of type `elem` for `value`: itself by default ([`Self::buffer_read`]).
    fn buffer_write(&self, _elem: ElementKind, value: String) -> String {
        value
    }
    /// Whether one kernel may use float types of two widths (`F32` and `F64` together). The default
    /// is yes; a dialect whose float-control declarations cannot name two widths says no, and such a
    /// kernel is a typed decline.
    fn mixed_float_widths(&self) -> bool {
        true
    }
    /// A float literal for `v`, already known to be a finite value exact at the kernel's float width, or `None`.
    fn lit_float(&self, _v: f64) -> Option<String> {
        None
    }
    /// `x` of type `from` converted to `to` (both `F32`, `F64`, `I32` or `U32` in a float kernel), the
    /// rounding of a float to integer conversion being `round`; the walker has already checked the
    /// combination is one it lowers. A float to integer conversion maps NaN to 0 and clamps to the
    /// destination range, an integer to float or float narrowing rounds to nearest even.
    fn convert(
        &self,
        _x: &str,
        _from: ElementKind,
        _to: ElementKind,
        _round: RoundMode,
    ) -> Option<String> {
        None
    }
    /// `Popc` or `Brev` of the 32-bit integer `x` (`signed` says which one), with a result of the same type:
    /// the set bits, or the bits in reverse order. `None` when not spelled. The walker asks only in a kernel whose every value is a 32-bit scalar.
    fn int_bits(&self, _op: UnaryOp, _x: &str, _signed: bool) -> Option<String> {
        None
    }
    /// A float unary op on `x`, or `None` when there is no exact spelling (the walker declines by name).
    fn float_unary(&self, _op: UnaryOp, _x: &str) -> Option<String> {
        None
    }
    /// NaN-propagating max (`is_max`) or min of `a` and `b`, `a` on ties; `None` when not spelled.
    fn float_minmax(&self, _is_max: bool, _a: &str, _b: &str) -> Option<String> {
        None
    }
    /// The type name of `t` in a float kernel (`float`, `uint`, `int`), or `None`.
    fn type_name(&self, _t: ElementKind) -> Option<String> {
        None
    }
    /// A boolean spelling of `value != 0` for a value of element type `t` in a float kernel (a float
    /// compares against a float zero, an integer leaf against an integer zero).
    fn truthy_of(&self, value: &str, _t: ElementKind) -> String {
        format!("({value} != 0)")
    }
    /// A hoisted temporary of type `ty` (from [`Self::type_name`]) holding `rhs`. A float one must be
    /// one a compiler may not fuse or reassociate the operations of (GLSL `precise`): the value of a
    /// float expression is pinned in such a temporary before it is stored.
    fn temp_typed(&self, ty: &str, name: &str, rhs: &str) -> String {
        format!("const {ty} {name} = {rhs};")
    }
    /// `x`, of integer type `from`, converted (wrapping) to the compute dtype, or `None` when there is
    /// no spelling. Only asked of a dialect whose [`Self::wide`] is true.
    fn cast_to_compute(&self, _x: &str, _from: ElementKind) -> Option<String> {
        None
    }
    /// Whether this dialect lowers the **ruled subgroup collectives** (board 506 "A": reductions, shuffles, votes, broadcasts at subgroup
    /// scope). The default is no: every `Collective` is then refused by name with the board 434 C marker, as before. A dialect that says yes
    /// spells them in [`Self::subgroup_collective`]; scans, user combines, `CollectiveTuple` and block scope stay refused by name whatever it says.
    fn subgroup_collectives(&self) -> bool {
        false
    }
    /// The expression a ruled subgroup collective evaluates to (assigned to the statement's result local), or the reason this dialect cannot
    /// spell it exactly (the walker turns that into a typed decline naming the statement). Only asked when [`Self::subgroup_collectives`] is true.
    ///
    /// # Errors
    /// The reason, in the dialect's terms.
    fn subgroup_collective(&self, _c: &SubgroupCollective<'_>) -> Result<String, String> {
        Err("this dialect has no spelling for a subgroup collective".to_string())
    }
    /// [`Self::prologue`] for a kernel that does (`collectives`) or does not use a subgroup collective: a dialect whose spelling needs a
    /// directive or an entry parameter (WGSL `enable subgroups;`) adds it here. The default ignores the flag.
    fn prologue_for(&self, layout: &Layout, _collectives: bool) -> String {
        self.prologue(layout)
    }
    /// The header, buffer and shared declarations and the opening of the entry function, with the
    /// locals declared (one line each) at the top of the entry.
    fn prologue(&self, layout: &Layout) -> String;
    /// The opening of a device function `name` of the compute dtype (ROADMAP 8g): `params` arguments `a0..`,
    /// a return value when `results > 0`, an out-parameter `o1..` for each value after the first, and its `locals`
    /// declared; `None` where the dialect lowers no call. `buffers` are the declarations [`Self::buffer_argument`] gave
    /// for the buffers this function is called on.
    fn function(
        &self,
        _name: &str,
        _params: usize,
        _results: usize,
        _locals: usize,
        _signed: bool,
        _buffers: &[String],
    ) -> Option<String> {
        None
    }
    /// The parameter declaring buffer `name` of a device function, in a dialect whose buffers are entry parameters
    /// (MSL); a call then passes the buffer by that name. `None` (the default): buffers are globals.
    fn buffer_argument(&self, _name: &str, _read_only: bool, _signed: bool) -> Option<String> {
        None
    }
    /// As [`Self::buffer_argument`], for the entry's shared (or `private`) array `name`, in a dialect whose arrays
    /// are declared in the entry. `None` (the default): arrays are globals.
    fn array_argument(&self, _name: &str, _private: bool, _signed: bool) -> Option<String> {
        None
    }
    /// As [`Self::buffer_argument`], for a buffer some function of the module applies an atomic to, in a dialect with
    /// [`Self::typed_atomics`]. A dialect that passes buffers and returns `None` declines atomics in a module.
    fn atomic_buffer_argument(&self, _name: &str, _signed: bool) -> Option<String> {
        None
    }
    /// As [`Self::atomic_buffer_argument`], for a shared array.
    fn atomic_array_argument(&self, _name: &str, _signed: bool) -> Option<String> {
        None
    }
    /// In a device function, write local `local` to out-parameter `o{i}`.
    fn out_store(&self, i: usize, local: u32) -> String {
        format!("o{i} = l{local};")
    }
    /// The argument that passes the variable `var` to an out-parameter.
    fn out_argument(&self, var: &str) -> String {
        var.to_string()
    }
    /// A variable `name` of the compute dtype, for a value a `Call` does not take.
    fn scratch(&self, _name: &str, _signed: bool) -> String {
        String::new()
    }
    /// The text the device functions are written before: where the entry begins in [`Self::prologue`].
    fn entry_marker(&self) -> &'static str {
        "void main()"
    }
    /// The arguments every device call passes first, which [`Self::function`] declares: the builtins of a dialect
    /// whose builtins are entry parameters.
    fn call_prefix(&self) -> &'static [&'static str] {
        &[]
    }
    /// The closing of the entry function.
    fn epilogue(&self) -> &'static str;
    /// An integer literal in the compute dtype.
    fn lit(&self, v: i64, signed: bool) -> String;
    /// The element `idx` of the buffer or shared array `name`.
    fn index(&self, name: &str, idx: &str, is_buffer: bool) -> String;
    /// The spelling of an execution id, or `None` when the dialect has none.
    fn exec(&self, id: ExecId, signed: bool) -> Option<String>;
    /// A binary op on two integers, or `None` when there is no spelling.
    fn binary(&self, op: BinaryOp, a: &str, b: &str, signed: bool) -> Option<String>;
    /// `a + b`, `a - b`, `a * b` (wrapping); `None` for a division.
    fn arith(&self, op: ArithOp, a: &str, b: &str) -> Option<String> {
        let sym = match op {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            _ => return None,
        };
        Some(format!("({a} {sym} {b})"))
    }
    /// Whether this instance spells native 2- and 4-lane integer vectors. Then a kernel whose packed
    /// values are used only through [`Self::vector`]'s operations reaches the dialect with its packed
    /// locals intact (declare them in the prologue); any other kernel is scalarized first.
    fn native_vectors(&self) -> bool {
        false
    }
    /// `Pack`, `Extract`, `Add`, `Sub`, `Mul`, `Min` or `Max` on a vector of `lanes` lanes of the compute dtype, or
    /// `None` when not spelled.
    fn vector(&self, _op: VectorOp, _lanes: u8, _args: &[String], _signed: bool) -> Option<String> {
        None
    }
    /// `cond != 0 ? a : b`.
    fn select(&self, cond: &str, a: &str, b: &str, signed: bool) -> String;
    /// A boolean spelling of `value != 0`.
    fn truthy(&self, value: &str, signed: bool) -> String {
        format!("({value} != {})", self.lit(0, signed))
    }
    /// A hoisted temporary declaration line (no indentation, no newline).
    fn temp(&self, name: &str, rhs: &str, signed: bool) -> String;
    /// The `For` counter's bound and step constants, declared once before the loop.
    fn bound(&self, name: &str, rhs: &str, signed: bool) -> String;
    /// A statement that synchronizes `scope` (and orders memory), or `None` when there is none.
    fn barrier(&self, scope: Scope) -> Option<String>;
    /// An expression applying atomic `op` to the element `elem` with `value`, giving the old value;
    /// `None` when the dialect has no spelling (the default).
    fn atomic_rmw(&self, _op: AtomicOp, _elem: &str, _value: &str) -> Option<String> {
        None
    }
    /// An expression compare-exchanging the element `elem`, giving the value found; `None` when
    /// the dialect has no spelling (the default).
    fn atomic_cas(&self, _elem: &str, _expected: &str, _desired: &str) -> Option<String> {
        None
    }
    /// The lines applying atomic `op` to `elem` and writing the old value to `dest`, if any. The
    /// default is one assignment of [`Self::atomic_rmw`]; a dialect whose atomics are statements with
    /// an out parameter (HLSL's `Interlocked*`) overrides it.
    fn atomic_rmw_lines(
        &self,
        op: AtomicOp,
        elem: &str,
        value: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        let call = self.atomic_rmw(op, elem, value)?;
        Some(vec![match dest {
            Some(l) => format!("{l} = {call};"),
            None => format!("{call};"),
        }])
    }
    /// Whether the dialect declares an atomically accessed buffer or array with a different type (WGSL
    /// `atomic<u32>`), so plain access to it goes through [`Self::atomic_load`] / [`Self::atomic_store`].
    fn typed_atomics(&self) -> bool {
        false
    }
    /// Whether an atomic at `scope` can be spelled (the default: every scope).
    fn atomic_scope_ok(&self, _scope: Scope) -> bool {
        true
    }
    /// An expression reading the element `elem` of an atomically typed buffer or array.
    fn atomic_load(&self, _elem: &str) -> Option<String> {
        None
    }
    /// A statement writing `value` to the element `elem` of an atomically typed buffer or array.
    fn atomic_store(&self, _elem: &str, _value: &str) -> Option<String> {
        None
    }
    /// The lines compare-exchanging `elem` and writing the value found to `dest`, if any. The default
    /// is one assignment of [`Self::atomic_cas`]; a dialect whose exchange can fail spuriously
    /// overrides it with a retry loop, because the IR's compare-exchange cannot.
    fn atomic_cas_lines(
        &self,
        elem: &str,
        expected: &str,
        desired: &str,
        dest: Option<&str>,
    ) -> Option<Vec<String>> {
        let call = self.atomic_cas(elem, expected, desired)?;
        Some(vec![match dest {
            Some(l) => format!("{l} = {call};"),
            None => format!("{call};"),
        }])
    }
    /// The lines for one weak compare-exchange of `elem`: `old` (if any) receives the value found and `stored` receives 1
    /// when `desired` was written and 0 otherwise. It is one atomic call, with no loop and nothing emitted around it.
    /// `order` is the order when it stores and `failure` the order of the load when it does not; a dialect spells them
    /// as operands of that one call, or returns `None` for a pair it cannot (the walker then declines by name). The
    /// default has no spelling.
    #[allow(clippy::too_many_arguments)]
    fn atomic_cas_weak_lines(
        &self,
        _elem: &str,
        _expected: &str,
        _desired: &str,
        _old: Option<&str>,
        _stored: &str,
        _order: MemoryOrder,
        _failure: MemoryOrder,
        _signed: bool,
    ) -> Option<Vec<String>> {
        None
    }
    /// A memory fence at `scope`, or `None` when the dialect has none without a barrier.
    fn fence(&self, scope: Scope, order: MemoryOrder) -> Option<String>;
}

pub(crate) fn is_narrow_int(t: ElementKind) -> bool {
    matches!(
        t,
        ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
    )
}

pub(crate) fn is_fp8(t: ElementKind) -> bool {
    matches!(t, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2)
}
