// SPDX-License-Identifier: MIT OR Apache-2.0
//! The GLSL spellings the shared walker asks for.

use std::fmt::Write;

use unpopped::backend::VectorOp;
use unpopped::exec::{ExecId, Scope};
use unpopped::ir::{ArithOp, BinaryOp, RoundMode, UnaryOp};
use unpopped::kernel::{AtomicOp, BufferRole, MemoryOrder};
use unpopped::kernel_interface::ParamsBlock;
use unpopped_vocab::ElementKind;
use vulkane_kernel_text::{BIT_OPS, COMPARISONS, Dialect, Layout, operator};

/// The GLSL dialect of [`vulkane_kernel_text::lower_kernel`].
#[derive(Copy, Clone, Debug, Default)]
pub struct Glsl;

/// The GLSL spellings for one kernel: 32-bit (`int`/`uint`) or, for an `I64`/`U64` kernel, 64-bit
/// (`int64_t`/`uint64_t`, `GL_ARB_gpu_shader_int64`).
#[derive(Clone, Debug)]
pub(crate) struct Text {
    pub(crate) wide: bool,
    /// Whether the compute dtype is signed (`I64`).
    pub(crate) signed: bool,
    /// Whether the compute dtype is a float (`float`, or `double` when `double`; every operation
    /// `precise`).
    pub(crate) float: bool,
    /// Whether that float is `F64` (`GL_ARB_gpu_shader_fp64`).
    pub(crate) double: bool,
    /// Whether that float is `F16` (`float16_t`, `GL_EXT_shader_explicit_arithmetic_types_float16`).
    pub(crate) half: bool,
    /// Whether that float is `Bf16`: values are `float`, rounded to bfloat16 after each operation by `bf16r`; a buffer
    /// element is its 16 bits (`uint16_t`).
    pub(crate) bf16: bool,
    /// Whether a 64-bit integer kernel applies an atomic (`GL_EXT_shader_atomic_int64`).
    pub(crate) atomics64: bool,
    /// Whether an `F32`/`F64` kernel applies an atomic (`GL_EXT_shader_atomic_float`).
    pub(crate) float_atomics: bool,
    /// The params block of a viewed kernel.
    pub(crate) params: Option<ParamsBlock>,
    /// Whether a 32-bit integer kernel has a 64-bit local (an element index).
    pub(crate) index64: bool,
    /// The lane count of each kernel local (`1` for a scalar).
    pub(crate) lanes: Vec<u8>,
}

impl Text {
    /// The scalar type name.
    fn ty(&self, signed: bool) -> &'static str {
        if self.float {
            return if self.double {
                "double"
            } else if self.half {
                "float16_t"
            } else {
                "float"
            };
        }
        match (self.wide, signed) {
            (false, true) => "int",
            (false, false) => "uint",
            (true, true) => "int64_t",
            (true, false) => "uint64_t",
        }
    }
}

/// Rounds an `f32` to bfloat16, ties to even, with integer operations (as `vulkane-spirv-emit` does). NaN is made the
/// canonical quiet one, so that cutting the low 16 bits in a store cannot turn it into an infinity.
const BF16_ROUND: &str = "float bf16r(float x)\n{\n    uint u = floatBitsToUint(x);\n    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;\n    return uintBitsToFloat(isnan(x) ? 0x7fc00000u : u);\n}\n";

/// One `spirv_execution_mode` line declaring `capability` and setting `mode` at `width`.
fn mode(capability: u32, mode: u32, width: u32) -> String {
    format!(
        "spirv_execution_mode(extensions = [\"SPV_KHR_float_controls\"], capabilities = [{capability}], {mode}, {width});\n"
    )
}

/// The shader's name for `OpFmaKHR`.
const FMA: &str = "vk_fma";

/// `source` with `OpFmaKHR` declared for the scalar, `vec2` and `vec4` of its float type, if it calls it. GLSL's own
/// `fma` is not used: Vulkan lets it round twice.
pub(crate) fn declare_fma(source: &mut String, text: &Text) {
    if !source.contains("vk_fma(") {
        return;
    }
    let vector = text.float_vector().0;
    let types = [
        text.ty(false).to_string(),
        format!("{vector}2"),
        format!("{vector}4"),
    ];
    let declarations: String = types
        .iter()
        .map(|t| {
            format!(
                "spirv_instruction(extensions = [\"SPV_KHR_fma\"], capabilities = [6030], id = 4427)\n{t} {FMA}({t} a, {t} b, {t} c);\n"
            )
        })
        .collect();
    if let Some(at) = source.find("void main()") {
        source.insert_str(at, &declarations);
    }
}

/// `source` with the extension line `debugPrintfEXT` needs, after `#version`, if it calls it.
pub(crate) fn declare_printf(source: &mut String) {
    if !source.contains("debugPrintfEXT(") {
        return;
    }
    let after_version = source
        .find("#version")
        .and_then(|at| source[at..].find('\n').map(|end| at + end + 1));
    if let Some(at) = after_version {
        source.insert_str(at, "#extension GL_EXT_debug_printf : enable\n");
    }
}

/// `x`, `y` or `z`.
fn axis(a: u8) -> Option<char> {
    ["x", "y", "z"]
        .get(usize::from(a))
        .and_then(|s| s.chars().next())
}

/// The GLSL type of an 8- or 16-bit integer element (GL_EXT_shader_explicit_arithmetic_types_int8
/// and _int16), or `None`.
fn narrow_ty(elem: ElementKind) -> Option<&'static str> {
    Some(match elem {
        ElementKind::I8 => "int8_t",
        ElementKind::U8 => "uint8_t",
        ElementKind::I16 => "int16_t",
        ElementKind::U16 => "uint16_t",
        _ => return None,
    })
}

/// The declared type and zero of a float-kernel element type.
fn float_elem(elem: ElementKind) -> Option<(&'static str, &'static str)> {
    Some(match elem {
        ElementKind::F16 => ("float16_t", "0.0hf"),
        ElementKind::F32 | ElementKind::Bf16 => ("float", "0.0"),
        ElementKind::F64 => ("double", "0.0lf"),
        ElementKind::I32 => ("int", "0"),
        ElementKind::U32 => ("uint", "0u"),
        ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2 => ("uint8_t", "uint8_t(0)"),
        _ => return None,
    })
}

/// A float conversion's range test: the exact bounds `[lo, hi)` of the 32-bit integer `to`, spelled
/// in the source float type, and the integer bounds the result clamps to.
fn int_bounds(to: ElementKind, double: bool) -> [String; 4] {
    let f = |v: &str| {
        if double {
            format!("{v}lf")
        } else {
            v.to_string()
        }
    };
    if to == ElementKind::I32 {
        [
            f("-2147483648.0"),
            f("2147483648.0"),
            "(-2147483647 - 1)".into(),
            "2147483647".into(),
        ]
    } else {
        [
            f("0.0"),
            f("4294967296.0"),
            "0u".into(),
            "4294967295u".into(),
        ]
    }
}

impl Text {
    /// The `layout`, buffer and shared declarations.
    fn declarations(&self, layout: &Layout) -> String {
        let t = self.ty(layout.signed);
        let [x, y, z] = layout.block;
        let mut s =
            format!("layout(local_size_x = {x}, local_size_y = {y}, local_size_z = {z}) in;\n");
        for b in &layout.buffers {
            if b.spec_local.is_some() {
                let _ = writeln!(
                    s,
                    "layout(constant_id = {}) const {t} {} = {};",
                    b.binding,
                    b.name,
                    if layout.signed { "1" } else { "1u" }
                );
                continue;
            }
            let access = match b.role {
                BufferRole::Read => "readonly ",
                BufferRole::Write => "writeonly ",
                _ => "",
            };
            let n = &b.name;
            let bt = float_elem(b.elem)
                .filter(|_| self.float)
                .map(|(ty, _)| {
                    if b.elem == ElementKind::Bf16 {
                        "uint16_t"
                    } else {
                        ty
                    }
                })
                .or_else(|| narrow_ty(b.elem))
                .unwrap_or(t);
            let _ = writeln!(
                s,
                "layout(std430, set = 0, binding = {}) {access}buffer B_{n} {{ {bt} data[]; }} {n};",
                b.binding
            );
        }
        if let Some(p) = &self.params {
            // std140 places a scalar at the next multiple of its size, which is the stated layout.
            let _ = writeln!(
                s,
                "layout(std140, set = 0, binding = {}) uniform Params {{",
                layout.buffers.len()
            );
            for f in &p.fields {
                let ty = match f.ty {
                    ElementKind::I64 => "int64_t",
                    ElementKind::I32 => "int",
                    _ => "uint",
                };
                let _ = writeln!(s, "    {ty} {};", f.name);
            }
            s.push_str("} params;\n");
        }
        for a in &layout.shared {
            let class = if a.private { "" } else { "shared " };
            let len = a.len_spec.clone().unwrap_or_else(|| a.len.to_string());
            let _ = writeln!(s, "{class}{t} {}[{len}];", a.name);
        }
        s
    }
}

impl Text {
    /// The extensions of an 8- or 16-bit integer buffer or local, only for the widths used.
    fn narrow_header(layout: &Layout) -> String {
        let elems: Vec<ElementKind> = layout
            .buffers
            .iter()
            .map(|b| b.elem)
            .chain(layout.local_elems.iter().copied())
            .collect();
        let has = |a: ElementKind, b: ElementKind| elems.iter().any(|e| *e == a || *e == b);
        let mut s = String::new();
        let fp8 = has(ElementKind::Fp8E4M3FN, ElementKind::Fp8E5M2);
        if has(ElementKind::I8, ElementKind::U8) || fp8 {
            s.push_str("#extension GL_EXT_shader_8bit_storage : require\n");
            s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require\n");
        }
        if has(ElementKind::I16, ElementKind::U16) {
            s.push_str("#extension GL_EXT_shader_16bit_storage : require\n");
            s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n");
        }
        s
    }

    /// The extension and float-control lines of a float kernel: `GL_ARB_gpu_shader_fp64` when a
    /// double is used, `DenormPreserve` and `SignedZeroInfNanPreserve` at each float width the kernel
    /// uses (its compute dtype, buffers and locals), and `RoundingModeRTE` where it rounds a
    /// conversion (`SPV_KHR_float_controls`, as the SPIR-V emitter declares them).
    fn float_header(&self, layout: &Layout) -> String {
        let elems = layout
            .buffers
            .iter()
            .map(|b| b.elem)
            .chain(layout.local_elems.iter().copied());
        let mut widths: Vec<u32> = vec![match (self.double, self.half) {
            (true, _) => 64,
            (_, true) => 16,
            _ => 32,
        }];
        for e in elems {
            let w = match e {
                ElementKind::F16 => 16,
                ElementKind::F32 => 32,
                ElementKind::F64 => 64,
                _ => continue,
            };
            if !widths.contains(&w) {
                widths.push(w);
            }
        }
        widths.sort_unstable();
        let mut s = String::new();
        if widths.contains(&64) {
            s.push_str("#extension GL_ARB_gpu_shader_fp64 : require\n");
        }
        if widths.contains(&16) {
            // Half arithmetic and 16-bit buffer elements.
            s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
            s.push_str("#extension GL_EXT_shader_16bit_storage : require\n");
        }
        s.push_str("#extension GL_EXT_spirv_intrinsics : require\n");
        for w in &widths {
            s.push_str(&mode(4464, 4459, *w));
            s.push_str(&mode(4466, 4461, *w));
        }
        for w in &layout.rte {
            s.push_str(&mode(4467, 4462, *w));
        }
        if self.bf16 {
            // The `f32` operation `bf16r` rounds again must round to nearest even itself. A `Bf16` kernel has no
            // conversion, so `layout.rte` is empty.
            s.push_str(&mode(4467, 4462, 32));
            s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require\n");
            s.push_str("#extension GL_EXT_shader_16bit_storage : require\n");
        }
        s
    }
}

/// The lane-wise NaN-propagating pick, `a` on ties: `mix` with a boolean vector selects, bit for bit.
fn nan_pick(a: &str, b: &str, cmp: &str) -> String {
    format!("mix(mix(mix({b}, {a}, {cmp}({a}, {b})), {b}, isnan({b})), {a}, isnan({a}))")
}

impl Text {
    /// The vector type prefix and zero literal of a float kernel's packed values.
    fn float_vector(&self) -> (&'static str, &'static str) {
        match (self.double, self.half) {
            (true, _) => ("dvec", "0.0lf"),
            (_, true) => ("f16vec", "0.0hf"),
            _ => ("vec", "0.0"),
        }
    }
}

impl Dialect for Text {
    fn name(&self) -> &'static str {
        "glsl"
    }

    fn raw_index(&self, byte_offset: &str) -> Option<String> {
        Some(format!("(({byte_offset}) >> 2)"))
    }

    fn int_bits(&self, op: UnaryOp, x: &str, signed: bool) -> Option<String> {
        // `bitCount` returns `int` whatever it is given.
        Some(match (op, signed) {
            (UnaryOp::Popc, true) => format!("bitCount({x})"),
            (UnaryOp::Popc, false) => format!("uint(bitCount({x}))"),
            (UnaryOp::Brev, _) => format!("bitfieldReverse({x})"),
            _ => return None,
        })
    }

    fn bitcast(&self, x: &str, from: ElementKind, to: ElementKind) -> Option<String> {
        use ElementKind::{F32, I32, U32};
        // Between `int` and `uint` a GLSL constructor keeps the bit pattern.
        let f = match (from, to) {
            (I32, U32) => "uint",
            (U32, I32) => "int",
            (F32, U32) => "floatBitsToUint",
            (F32, I32) => "floatBitsToInt",
            (U32, F32) => "uintBitsToFloat",
            (I32, F32) => "intBitsToFloat",
            _ => return None,
        };
        Some(format!("{f}({x})"))
    }

    fn print(&self, literal: &str, args: &[String]) -> Option<String> {
        let args: String = args.iter().map(|a| format!(", {a}")).collect();
        Some(format!("debugPrintfEXT({literal}{args});"))
    }

    fn array_length(&self, buffer: &str) -> Option<String> {
        Some(format!("{buffer}.data.length()"))
    }

    fn view_offset(&self, buffer: u32, coords: &[String]) -> Option<String> {
        self.params.as_ref()?;
        let mut at = format!("params.b{buffer}_base");
        for (d, c) in coords.iter().enumerate() {
            let _ = write!(at, " + int64_t({c}) * params.b{buffer}_stride{d}");
        }
        // GLSL indexes with 32 bits: exact for every in-range element.
        Some(format!("int({at})"))
    }

    fn scalar_param(&self, param: usize) -> Option<String> {
        self.params.as_ref().map(|_| format!("params.p{param}"))
    }

    fn wide(&self) -> bool {
        self.wide
    }

    fn float(&self) -> bool {
        self.float
    }

    fn double(&self) -> bool {
        self.double
    }

    fn half(&self) -> bool {
        self.half
    }

    fn bfloat(&self) -> bool {
        self.bf16
    }

    fn fp8(&self) -> bool {
        true
    }

    fn fp8_convert(
        &self,
        x: &str,
        from: ElementKind,
        to: ElementKind,
        clamp: bool,
    ) -> Option<String> {
        Some(match (from, to) {
            (ElementKind::F32, _) => {
                format!("{}_enc({x}, {clamp})", crate::fp8::prefix(to)?)
            }
            _ => format!("{}_dec({x})", crate::fp8::prefix(from)?),
        })
    }

    fn buffer_read(&self, elem: ElementKind, element: String) -> String {
        if elem == ElementKind::Bf16 {
            format!("uintBitsToFloat(uint({element}) << 16)")
        } else {
            element
        }
    }

    fn buffer_write(&self, elem: ElementKind, value: String) -> String {
        if elem == ElementKind::Bf16 {
            format!("uint16_t(floatBitsToUint({value}) >> 16)")
        } else {
            value
        }
    }

    fn fma(&self, a: &str, b: &str, c: &str) -> Option<String> {
        (self.float && !self.bf16).then(|| format!("{FMA}({a}, {b}, {c})"))
    }

    fn arith(&self, op: ArithOp, a: &str, b: &str) -> Option<String> {
        let sym = match op {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            _ => return None,
        };
        Some(if self.bf16 {
            format!("bf16r({a} {sym} {b})")
        } else {
            format!("({a} {sym} {b})")
        })
    }

    fn index64_lit(&self, v: i64, signed: bool) -> Option<String> {
        // The bit pattern as an unsigned literal, so `i64::MIN` needs no negation.
        let bits = v as u64;
        Some(if signed {
            format!("int64_t({bits}UL)")
        } else {
            format!("{bits}UL")
        })
    }

    fn narrow_ints(&self) -> bool {
        true
    }

    fn mixed_float_widths(&self) -> bool {
        // glslang keeps one `spirv_execution_mode` per mode, so a second width would silently replace
        // the first (measured with glslang 16.2: `DenormPreserve 32` then `64` leaves only 64).
        false
    }

    fn lit_float(&self, v: f64) -> Option<String> {
        // `{:?}` of an `f32` is the shortest text that reads back to the same value, with a `.` or an
        // exponent, so it is a GLSL `float` literal.
        let text = if self.double {
            format!("{v:?}lf")
        } else if self.half {
            format!("{:?}hf", v as f32)
        } else {
            format!("{:?}", v as f32)
        };
        Some(if text.starts_with('-') {
            format!("({text})")
        } else {
            text
        })
    }

    fn float_unary(&self, op: UnaryOp, x: &str) -> Option<String> {
        // Exact in Vulkan (`OpFNegate`, `FAbs`, `Floor`, `Ceil`, `Trunc`, `RoundEven`) or one
        // correctly rounded multiply (`Sqr`).
        Some(match op {
            UnaryOp::Neg => format!("(-{x})"),
            UnaryOp::Abs => format!("abs({x})"),
            UnaryOp::Sqr if self.bf16 => format!("bf16r({x} * {x})"),
            UnaryOp::Sqr => format!("({x} * {x})"),
            UnaryOp::Floor => format!("floor({x})"),
            UnaryOp::Ceil => format!("ceil({x})"),
            UnaryOp::Trunc => format!("trunc({x})"),
            UnaryOp::Round => format!("roundEven({x})"),
            _ => return None,
        })
    }

    fn truthy_of(&self, value: &str, t: ElementKind) -> String {
        let zero = match t {
            ElementKind::F64 => "0.0lf",
            ElementKind::F16 => "0.0hf",
            ElementKind::F32 | ElementKind::Bf16 => "0.0",
            ElementKind::I32 => "0",
            _ => "0u",
        };
        format!("({value} != {zero})")
    }

    fn float_minmax(&self, is_max: bool, a: &str, b: &str) -> Option<String> {
        // NaN-propagating, `a` on ties: the KISS-Ops `max_prop`/`min_prop` decomposition.
        let cmp = if is_max { ">=" } else { "<=" };
        Some(format!(
            "(isnan({a}) ? {a} : (isnan({b}) ? {b} : ({a} {cmp} {b} ? {a} : {b})))"
        ))
    }

    fn convert(
        &self,
        x: &str,
        from: ElementKind,
        to: ElementKind,
        round: RoundMode,
    ) -> Option<String> {
        if self.index64 {
            // Between the 32- and 64-bit integers GLSL's conversion extends by the source and truncates (wraps).
            let ty = match (from, to) {
                (_, ElementKind::I64) => Some("int64_t"),
                (_, ElementKind::U64) => Some("uint64_t"),
                (ElementKind::I64 | ElementKind::U64, ElementKind::I32) => Some("int"),
                (ElementKind::I64 | ElementKind::U64, ElementKind::U32) => Some("uint"),
                _ => None,
            };
            if let Some(ty) = ty {
                return Some(format!("{ty}({x})"));
            }
        }
        if let Some(ty) = narrow_ty(to) {
            // An integer to an 8/16-bit integer: GLSL's conversion truncates (wraps).
            return Some(format!("{ty}({x})"));
        }
        if matches!(
            from,
            ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
        ) {
            // An 8/16-bit integer widened: sign-extended when signed, zero-extended when not.
            let ty = if to == ElementKind::I32 {
                "int"
            } else {
                "uint"
            };
            return Some(format!("{ty}({x})"));
        }
        if to == ElementKind::F16 && matches!(from, ElementKind::I32 | ElementKind::U32) {
            // Through `float`: the harness device rounds a direct int to half conversion toward zero despite
            // `RoundingModeRTE` 16 (2051 gives 2050). An integer `float` cannot hold is past the half range, so
            // the first step never changes the result.
            return Some(format!("float16_t(float({x}))"));
        }
        // A half is exact as a `float`, so its integer conversion is `float`'s.
        let (x, from) = if from == ElementKind::F16 && to != ElementKind::F16 {
            (format!("float({x})"), ElementKind::F32)
        } else {
            (x.to_string(), from)
        };
        let (ty, _) = float_elem(to)?;
        let src_float = matches!(from, ElementKind::F32 | ElementKind::F64);
        if !src_float || matches!(to, ElementKind::F32 | ElementKind::F64) {
            // int to int (wraps), int to float and float to float (rounded to nearest even under the
            // module's `RoundingModeRTE`, or exact when widening): GLSL's own conversion.
            return Some(format!("{ty}({x})"));
        }
        // Float to integer: round per the mode, NaN to 0, clamp to the range; the conversion itself is
        // undefined out of range, so it only ever sees an in-range value.
        let round_fn = match round {
            RoundMode::NearestEven => "roundEven",
            RoundMode::TowardZero => "trunc",
            RoundMode::TowardNegInf => "floor",
            RoundMode::TowardPosInf => "ceil",
            _ => return None,
        };
        let [lo, hi, lo_i, hi_i] = int_bounds(to, from == ElementKind::F64);
        let zero_f = if from == ElementKind::F64 {
            "0.0lf"
        } else {
            "0.0"
        };
        let zero_i = if to == ElementKind::I32 { "0" } else { "0u" };
        let r = format!("{round_fn}({x})");
        Some(format!(
            "(isnan({x}) ? {zero_i} : ({r} >= {hi} ? {hi_i} : ({r} < {lo} ? {lo_i} : {ty}(({r} >= {lo} && {r} < {hi}) ? {r} : {zero_f}))))"
        ))
    }

    fn type_name(&self, t: ElementKind) -> Option<String> {
        match t {
            ElementKind::F16 => Some("float16_t".to_string()),
            ElementKind::F32 | ElementKind::Bf16 => Some("float".to_string()),
            ElementKind::F64 => Some("double".to_string()),
            ElementKind::U32 => Some("uint".to_string()),
            ElementKind::I32 => Some("int".to_string()),
            ElementKind::I64 if self.index64 => Some("int64_t".to_string()),
            ElementKind::U64 if self.index64 => Some("uint64_t".to_string()),
            ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2 => Some("uint8_t".to_string()),
            other => narrow_ty(other).map(str::to_string),
        }
    }

    fn temp_typed(&self, ty: &str, name: &str, rhs: &str) -> String {
        // A float temporary is `precise`: glslang then decorates every operation contributing to it
        // `NoContraction`, so a driver cannot fuse `a * b + c` into an FMA the source does not ask for.
        let precise = if matches!(
            ty,
            "float"
                | "double"
                | "float16_t"
                | "vec2"
                | "vec4"
                | "dvec2"
                | "dvec4"
                | "f16vec2"
                | "f16vec4"
        ) {
            "precise "
        } else {
            ""
        };
        format!("{precise}const {ty} {name} = {rhs};")
    }

    fn cast_to_compute(&self, x: &str, from: ElementKind) -> Option<String> {
        let integer = matches!(
            from,
            ElementKind::I32 | ElementKind::U32 | ElementKind::I64 | ElementKind::U64
        );
        // GLSL converts an integer to another width and signedness modulo 2^N, so this wraps.
        integer.then(|| format!("{}({x})", self.ty(self.signed)))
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
        let zero = if signed { "0" } else { "0u" };
        let args = (0..params)
            .map(|a| format!("{t} x{a}"))
            .chain((1..results).map(|i| format!("out {t} o{i}")))
            .collect::<Vec<_>>()
            .join(", ");
        let ret = if results > 0 { t } else { "void" };
        let mut s = format!("{ret} {name}({args})\n{{\n");
        for i in 0..locals {
            let _ = writeln!(s, "    {t} l{i} = {zero};");
        }
        Some(s)
    }

    fn scratch(&self, name: &str, signed: bool) -> String {
        format!("{} {name};", self.ty(signed))
    }

    fn prologue(&self, layout: &Layout) -> String {
        let t = self.ty(layout.signed);
        let mut s = String::from(
            "// Generated by vulkane-glsl-emit (lower_kernel): do not edit.\n#version 450\n",
        );
        if self.wide || self.index64 || self.params.is_some() {
            s.push_str(
                "#extension GL_ARB_gpu_shader_int64 : require
",
            );
        }
        if self.atomics64 {
            s.push_str("#extension GL_EXT_shader_atomic_int64 : require\n");
        }
        if self.float_atomics {
            s.push_str(
                "#extension GL_EXT_shader_atomic_float : require
",
            );
        }
        if self.float {
            s.push_str(&self.float_header(layout));
        }
        s.push_str(&Self::narrow_header(layout));
        if layout.subgroup {
            s.push_str("#extension GL_KHR_shader_subgroup_basic : enable\n");
        }
        s.push_str(&self.declarations(layout));
        if self.bf16 {
            s.push_str(BF16_ROUND);
        }
        s.push_str(&crate::fp8::helpers(layout));
        s.push_str("void main()\n{\n");
        for i in 0..layout.locals {
            if let Some(n) = self.lanes.get(i).filter(|n| self.float && **n > 1) {
                let (v, zero) = self.float_vector();
                let _ = writeln!(s, "    precise {v}{n} l{i} = {v}{n}({zero});");
                continue;
            }
            if self.float {
                let (ty, zero) = layout
                    .local_elems
                    .get(i)
                    .copied()
                    .and_then(float_elem)
                    .unwrap_or(("float", "0.0"));
                let precise = if matches!(ty, "float" | "double" | "float16_t") {
                    "precise "
                } else {
                    ""
                };
                let _ = writeln!(s, "    {precise}{ty} l{i} = {zero};");
                continue;
            }
            if let Some(ty) = layout.local_elems.get(i).copied().and_then(narrow_ty) {
                let _ = writeln!(s, "    {ty} l{i} = {ty}(0);");
                continue;
            }
            let long = layout.local_elems.get(i).filter(|_| self.index64);
            if let Some(ElementKind::I64) = long {
                let _ = writeln!(s, "    int64_t l{i} = int64_t(0);");
                continue;
            }
            if let Some(ElementKind::U64) = long {
                let _ = writeln!(s, "    uint64_t l{i} = uint64_t(0);");
                continue;
            }
            // A viewed kernel's counters and extents keep their own signedness.
            let own = layout
                .local_elems
                .get(i)
                .filter(|_| self.params.is_some())
                .map(|e| *e == ElementKind::I32);
            if let Some(signed) = own {
                let (ty, zero) = if signed { ("int", "0") } else { ("uint", "0u") };
                let _ = writeln!(s, "    {ty} l{i} = {zero};");
                continue;
            }
            if let Some(n) = self.lanes.get(i).filter(|n| **n > 1) {
                let v = if layout.signed { "ivec" } else { "uvec" };
                let _ = writeln!(s, "    {v}{n} l{i} = {v}{n}(0);");
                continue;
            }
            let init = layout
                .spec_init(i)
                .map_or_else(|| self.lit(0, layout.signed), str::to_string);
            let _ = writeln!(s, "    {t} l{i} = {init};");
        }
        s
    }

    fn epilogue(&self) -> &'static str {
        "}\n"
    }

    fn lit(&self, v: i64, signed: bool) -> String {
        if self.float {
            return self.lit_float(v as f64).unwrap_or_default();
        }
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

    fn index(&self, name: &str, idx: &str, is_buffer: bool) -> String {
        // GLSL indexes with a 32-bit integer (glslang rejects a 64-bit one), so a 64-bit index is narrowed. The
        // narrowing is exact below element 2^31, the crate's stated limit; `uint` would not lift it, since it reaches
        // SPIR-V as a 32-bit `OpAccessChain` index, which is read as signed.
        let idx = &if self.wide || self.index64 {
            format!("int({idx})")
        } else {
            idx.to_string()
        };
        if is_buffer {
            format!("{name}.data[{idx}]")
        } else {
            format!("{name}[{idx}]")
        }
    }

    fn exec(&self, id: ExecId, signed: bool) -> Option<String> {
        let subgroup = match id {
            ExecId::LaneId => Some("gl_SubgroupInvocationID"),
            ExecId::SubgroupId => Some("gl_SubgroupID"),
            ExecId::SubgroupSize => Some("gl_SubgroupSize"),
            _ => None,
        };
        if let Some(v) = subgroup {
            return Some(if signed && !self.wide {
                format!("int({v})")
            } else {
                v.to_string()
            });
        }
        let (var, a) = match id {
            ExecId::ThreadIdx(a) => ("gl_LocalInvocationID", a),
            ExecId::BlockIdx(a) => ("gl_WorkGroupID", a),
            _ => return None,
        };
        let v = format!("{var}.{}", axis(a)?);
        // A wide kernel keeps an execution id the `u32` the IR types it as.
        Some(if signed && !self.wide {
            format!("int({v})")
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
            BinaryOp::Min if !self.wide => return Some(format!("min({a}, {b})")),
            BinaryOp::Max if !self.wide => return Some(format!("max({a}, {b})")),
            BinaryOp::Shl => "<<",
            BinaryOp::Shr => ">>",
            _ => return None,
        };
        let mask = if self.wide { 63 } else { 31 };
        Some(format!("({a} {sym} ({b} & {}))", self.lit(mask, signed)))
    }

    fn native_vectors(&self) -> bool {
        !(self.bf16 || self.wide || self.index64 || self.params.is_some())
    }

    fn vector(&self, op: VectorOp, lanes: u8, args: &[String], signed: bool) -> Option<String> {
        let ty = match (self.float, signed) {
            (true, _) => self.float_vector().0,
            (false, true) => "ivec",
            (false, false) => "uvec",
        };
        Some(match (op, args) {
            (VectorOp::Pack, _) => format!("{ty}{lanes}({})", args.join(", ")),
            (VectorOp::Extract(i), [v]) => format!("{v}[{i}]"),
            (VectorOp::Add, [a, b]) => format!("({a} + {b})"),
            (VectorOp::Sub, [a, b]) => format!("({a} - {b})"),
            (VectorOp::Mul, [a, b]) => format!("({a} * {b})"),
            (VectorOp::Fma, [a, b, c]) => return Dialect::fma(self, a, b, c),
            (VectorOp::Min, [a, b]) if self.float => nan_pick(a, b, "lessThanEqual"),
            (VectorOp::Max, [a, b]) if self.float => nan_pick(a, b, "greaterThanEqual"),
            (VectorOp::Min, [a, b]) => format!("min({a}, {b})"),
            (VectorOp::Max, [a, b]) => format!("max({a}, {b})"),
            _ => return None,
        })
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
        match scope {
            Scope::Block => {
                Some("memoryBarrierShared(); memoryBarrierBuffer(); barrier();".to_string())
            }
            Scope::Subgroup => Some("subgroupMemoryBarrier(); subgroupBarrier();".to_string()),
            _ => None,
        }
    }

    fn atomic_rmw(&self, op: AtomicOp, elem: &str, value: &str) -> Option<String> {
        // A float kernel has `Add` and `Exchange` only, and `F16` has neither.
        if self.float
            && (self.half || self.bf16 || !matches!(op, AtomicOp::Add | AtomicOp::Exchange))
        {
            return None;
        }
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
        Some(format!("{f}({elem}, {value})"))
    }

    fn atomic_cas(&self, elem: &str, expected: &str, desired: &str) -> Option<String> {
        if self.float {
            return None;
        }
        Some(format!("atomicCompSwap({elem}, {expected}, {desired})"))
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
        // The strong `atomicCompSwap` satisfies the weak contract. It has no order operand: relaxed/relaxed only.
        if self.float || order != MemoryOrder::Relaxed || failure != MemoryOrder::Relaxed {
            return None;
        }
        let ty = self.ty(signed);
        let (one, zero) = (self.lit(1, signed), self.lit(0, signed));
        let mut lines = vec![
            "{".to_string(),
            format!("    const {ty} cas_x = {expected};"),
            format!("    const {ty} cas_o = atomicCompSwap({elem}, cas_x, {desired});"),
        ];
        if let Some(l) = old {
            lines.push(format!("    {l} = cas_o;"));
        }
        lines.push(format!("    {stored} = (cas_o == cas_x ? {one} : {zero});"));
        lines.push("}".to_string());
        Some(lines)
    }

    fn fence(&self, scope: Scope, _order: MemoryOrder) -> Option<String> {
        let call = match scope {
            Scope::Block => "groupMemoryBarrier",
            Scope::Device => "memoryBarrier",
            Scope::Subgroup => "subgroupMemoryBarrier",
            _ => return None,
        };
        Some(format!("{call}();"))
    }
}
