// SPDX-License-Identifier: MIT OR Apache-2.0
//! IR to SPIR-V compute-shader lowering: the [`SpirV`] backend.
//!
//! Unlike the text backends this one emits a binary module. It builds the module with
//! [`rspirv`]'s builder and hands the words to Unpopped through
//! [`GeneratedKernel::with_words`] (Unpopped 0.37.1); the kernel's `source` carries the
//! module's disassembly, the human text the words were built from.
//!
//! ## How the body is lowered
//!
//! The body math goes through the same language-neutral [`lower_dag`] every other backend
//! uses, so sharing, hoisting and the plan gate are not reimplemented. Only the spellers
//! differ: an operand "spelling" here is a SPIR-V result id (decimal text), and each speller
//! emits its instruction into the builder and returns the new id. `lower_dag` visits a node
//! after its operands and memoizes it, so every id is defined before it is used.
//!
//! ## Module shape (Vulkan 1.1, SPIR-V 1.3)
//!
//! - `Shader`, `Logical GLSL450`, one `GLCompute` entry point named like the kernel, `LocalSize 256 1 1`.
//! - Descriptor set 0: `input0..input{n-1}` at bindings `0..n-1`, `output` at binding `n`. Each is a
//!   `StorageBuffer` block holding one run-time array of the element type.
//! - The body runs for `GlobalInvocationId.x` with **no bounds guard**: dispatch exactly `n / 256`
//!   groups, as the Slang emitter does.
//!
//! ## Subnormals
//!
//! A float kernel declares `DenormPreserve` for its width (capability `DenormPreserve`, extension
//! `SPV_KHR_float_controls`), the module-level equivalent of the `-denorm-mode-fp32 preserve`
//! argument `fishstringer-slang-emit` asks its consumer to pass. A device that cannot honour it
//! must refuse the pipeline; whether a device does is a measurement (see `fishstringer-slang-emit`'s
//! module docs), not something to read off feature bits.
//!
//! ## Float kernels (`F32`/`F64`): semantics and per-op accuracy
//!
//! `Backend::lower_kernel` lowers `F32`/`F64` kernels (the plan path is unchanged). The oracle is
//! IEEE, as C without `-ffast-math` (the `Numerics` default: denormals honoured, no flush): the
//! module declares `SignedZeroInfNanPreserve` and `DenormPreserve` at the kernel's width, so NaN,
//! infinities, signed zeros and denormals are kept; every `OpFMul`/`OpFAdd`/`OpFSub` is
//! `NoContraction` (no FMA the source does not ask for, fuel#568; the Unpopped oracle rounds a statement once at f64 and cannot tell); nothing is `RelaxedPrecision`. The
//! host must check [`required_features`]: `Float64` needs `shaderFloat64`, and the two modes need
//! `shaderDenormPreserveFloat{32,64}` and `shaderSignedZeroInfNanPreserveFloat{32,64}`
//! (`vulkane::safe::PhysicalDevice::float_controls_properties`); **the driver is not a guard**.
//!
//! A kernel op is lowered only when the Vulkan guarantee is no looser than the contract tier
//! Unpopped rates it at (`contract.rs`); otherwise it is declined by name. Source: Vulkan
//! specification, appendix *Vulkan Environment for SPIR-V*, section *Precision of Individual
//! Operations*, Table "Precision of Core SPIR-V Instructions" and Table "Precision of GLSL.std.450
//! Instructions". At 64 bits the spec says only "at least that of single precision".
//!
//! | op (IR) | SPIR-V | Vulkan bound (32-bit) | contract tier | kernel |
//! |---|---|---|---|---|
//! | `Add`, `Sub`, `Mul` | `OpFAdd`/`OpFSub`/`OpFMul` | correctly rounded | 0 ulp | lowered |
//! | `Neg` | `OpFNegate` | correct result | 0 | lowered |
//! | `Abs`, `Floor`, `Ceil`, `Trunc`, `Round` (half to even) | `FAbs`, `Floor`, `Ceil`, `Trunc`, `RoundEven` | correctly rounded / correct result | 0 | lowered |
//! | `Sqr`, `Relu`, `Sign`, `Step`, `Max`, `Min`, `Cmp*` | `OpFMul`, compares, selects, `OpIsNan` | exact / correctly rounded | 0 | lowered |
//! | `FmaxIeee`, `FminIeee` | `NMax`, `NMin` | correct result | 0 | lowered |
//! | `Rsqrt` | `InverseSqrt` | 2 ULP | 2 | lowered at `F32` only |
//! | `Div`, `Recip` | `OpFDiv` | **2.5 ULP** for \|y\| in [2^-126, 2^126]; the oracle divides correctly rounded | 0 | **declined** |
//! | `Sqrt` | `Sqrt` | "Inherited from 1.0 / inversesqrt()", not correctly rounded | 0 | **declined** |
//! | `Exp`, `Exp2` | `Exp`, `Exp2` | 3 + 2 x \|x\| ULP | 2 | **declined** (3 > 2) |
//! | `Log`, `Log2` | `Log`, `Log2` | 3 ULP outside [0.5, 2.0]; absolute error < 2^-21 inside | 1 | **declined** |
//! | `Sin`, `Cos` | `Sin`, `Cos` | absolute error <= 2^-11 inside [-pi, pi], no ULP bound | 2 | **declined** |
//! | `Atan` | `Atan` | 4096 ULP | 2 | **declined** |
//! | `Tan`, `Asin`, `Acos`, `Sinh`, `Cosh`, `Tanh` | `Tan`, `Asin`, `Acos`, `Sinh`, `Cosh`, `Tanh` | "inherited from" a formula over `sin`/`cos`/`atan2`/`exp`/`sqrt` | 2 to 4 | **declined** |
//! | `Sigmoid`, `Silu`, `Expm1`, `Log1p`, `Log10` | composites of `Exp`/`Log`/`OpFDiv` | inherit the above | 1 to 3 | **declined** |
//! | `Rem`, `RemTrunc` | `OpFRem` or floor-composite | "Inherited from x - y x trunc(x/y)" (uses `OpFDiv`); the spec notes the error "can be large" | 0 | **declined** |
//! | `Pow`, `Atan2` | `Pow`, `Atan2` | "inherited from exp2(y x log2(x))"; 4096 ULP | n/a | **declined** |
//!
//! `OpFDiv`'s 2.5 ULP is looser than the correctly rounded division the oracle does, so a float
//! `Div` is declined at both widths rather than lowered under a tier the device does not promise.
//! **Source of the bounds:** the AsciiDoc source `appendices/spirvenv.adoc` of
//! `KhronosGroup/Vulkan-Docs` (branch `main`, 245,214 bytes), read whole on 2026-11-23 at 10:33 UTC
//! with a read-only `gh api repos/KhronosGroup/Vulkan-Docs/contents/appendices/spirvenv.adoc`;
//! the tables are "Precision of Core SPIR-V Instructions" and "Precision of GLSL.std.450
//! Instructions". The `sqrt()` cell reads "Inherited from 1.0 / inversesqrt()" and the `OpFDiv` cell
//! "2.5 ULP for |y| = 0 or |y| in the range [2^-126, 2^126]", so both stay declined; no
//! transcendental's bound is within its contract tier, so none is lowered. A kernel needing them
//! must wait for an op with a bound inside the tier (a polyfill, or a device that promises more).
//!
//! ### What the oracle assumes, and which control that justifies
//!
//! Read at `origin/main` 08f6780d of the Unpopped repository:
//! - **Denormals are honoured.** `Numerics::default()` is `ftz: false`, `round: NearestEven`
//!   (`crates/unpopped/src/ir.rs`, `impl Default for Numerics`); flushing is an opt-in qualifier
//!   (`ftz_f32`, `numerics.rs`). So a kernel must not flush: `DenormPreserve`.
//! - **NaN payloads and the sign of zero are kept where the IR moves bits.** `Select` arms and
//!   `Max`/`Min` winners move verbatim, "so -0.0 / NaN payloads / signaling survive"
//!   (`oracle/expr_eval.rs`, the `Select` arm and the bit-preserving `Max`/`Min` comment, NaN-first
//!   ordering). That needs infinities, NaNs and signed zeros preserved through those ops:
//!   `SignedZeroInfNanPreserve`.
//! - **Arithmetic is compared tolerantly:** `Fidelity::Tolerant` is "both-NaN payload-agnostic equal;
//!   +-0 equal" (`oracle/fidelity.rs`), so arithmetic results are not required to carry a NaN
//!   payload or a zero's sign; the device tests here are stricter (bit-exact except that every NaN
//!   equals every NaN).
//!
//! `NoContraction` is evidenced by an **instruction-count unit test only** (every `OpFMul`/
//! `OpFAdd`/`OpFSub` is decorated): the harness GPU did not fuse the multiply-add, so no device
//! test distinguishes the decorated module from an undecorated one.
//!
//! ## 64-bit integers (kernels only): a host contract
//!
//! `Backend::lower_kernel` lowers `I64`/`U64` kernels (capability `Int64`, plus `Int64Atomics` for a
//! 64-bit atomic); the plan path (`Backend::lower`) still declines them. **A module using `Int64`
//! requires the host to have enabled `shaderInt64` when it created the device**
//! (`vulkane::safe::DeviceFeatures::new().with_shader_int64()` in `DeviceCreateInfo::enabled_features`;
//! 64-bit atomics also need `with_shader_buffer_int64_atomics()` or `with_shader_shared_int64_atomics()`
//! for the memory they touch). The emitter cannot see the device and the driver is no guard: a
//! device created without the feature ran an `Int64` module without error on this lane's harness GPU.
//! [`required_features`] reads a generated module's capabilities so the host can check first.
//! A kernel's `Cast` is **wrapping only** (integer to the compute dtype); it is no saturating cast.
//!
//! ## Float atomics (kernels only): a host contract
//!
//! In an `F32`/`F64` kernel `AtomicRmw` `Add` lowers to `OpAtomicFAddEXT` and `Exchange` to
//! `OpAtomicExchange`, on a buffer or a workgroup array. The host creates the device with
//! `VK_EXT_shader_atomic_float` and the feature for the width and memory touched (for example
//! `with_shader_buffer_float32_atomic_add()`; an exchange needs `..._float32_atomics()`).
//! [`required_features`] reports an add's capability (`atomic_float32_add`/`atomic_float64_add`), not an
//! exchange's feature. `F16` atomics are declined. Workgroup-array float atomics are not device-tested.
//!
//! ## `Bf16` kernels
//!
//! `Bf16` is a kernel compute dtype, never a plan dtype. A buffer element is its 16 bits and the arithmetic is `f32`,
//! rounded back to bfloat16 (ties to even) with integer instructions after every `+`, `-`, `*` and square;
//! `VK_KHR_shader_bfloat16` is not used. The host enables `shaderInt16` and `storageBuffer16BitAccess`, and the device
//! must report `DenormPreserve`, `SignedZeroInfNanPreserve` and `RoundingModeRTE` for 32-bit floats (the last only for
//! a kernel that rounds): [`required_features`] names them. A bfloat16 subnormal is an `f32` subnormal, so a device
//! without `shaderDenormPreserveFloat32` cannot run these kernels. A literal must be exactly a bfloat16; casts to or
//! from `Bf16`, atomics, and buffers or locals of another float width are declined.
//!
//! ## FP8 storage
//!
//! An `F32` kernel may hold `Fp8E4M3FN` and `Fp8E5M2` buffers and locals (their 8 bits) and `Cast` each to and from
//! `F32`, with integer instructions and as `unpopped`'s oracle converts them; from `F32` is `NearestEven` with `Wrap`
//! or `ClampFinite`. The host enables `shaderInt8` and `storageBuffer8BitAccess`. FP8 is never a compute dtype, and
//! every operator over an FP8 value is declined. A float operator over `F16` or `F64` values in an `F32` kernel is
//! declined too: reach `F32` through a `Cast`.
//!
//! ## v1 scope (honest boundary)
//!
//! - Dtypes: `F32`/`F32Strict`, `F64` (`Float64`), `I32`, `U32`. Everything else is declined through
//!   [`Backend::supports_dtype`].
//! - `F64` spells only the ops GLSL.std.450 defines at 64 bits (`Sqrt`, `FAbs`, rounding, `NMin`/`NMax`,
//!   comparisons, `FRem`); the transcendentals are declined at `F64`, not approximated.
//! - Integers (`I32`/`U32`) follow Unpopped's total rule (`docs/int-div-shift-semantics.md`; the
//!   backend declares [`Backend::total_integer_ops`]): `Div` by zero and signed `MIN / -1` give the
//!   dividend, an integer `Rem` is Unpopped's `Select` composition over it, and a shift count is
//!   masked to the width. Comparisons give `1`/`0` in the dtype; `ConstInt` is exact or declined.
//! - Schedule: `Scalar` only, single output, no runtime `Param`s.
//! - The same declined set as `unpopped-slang`: `Erf`, `Erfc`, `Gelu`, `Lgamma`, `Cbrt`, `Asinh`,
//!   `Acosh`, `Atanh`, `Copysign`, `Nextafter`, `Fma`, `Cast`, `Bitcast`, so the emitters can be
//!   checked against each other on the same ops. The kernel path lowers `Fma` in `F16`, `F32` and `F64`
//!   kernels as `OpFmaKHR`; the host enables `VK_KHR_shader_fma` and the width's `shaderFmaFloat*`
//!   (see [`required_features`]).

mod accuracy;
mod bf16;
mod cast;
mod family;
mod features;
mod fp8;
mod half;
mod ids;
mod kernel;
mod operands;
mod ops;
mod patent_decline;
mod rte;
mod skeleton;

use std::cell::RefCell;

use rspirv::binary::{Assemble, Disassemble};
use rspirv::dr::Builder;
use rspirv::spirv::{ExecutionMode, ExecutionModel, FunctionControl, Word};
use unpopped::backend::{
    Backend, DtypeSupport, GeneratedKernel, LowerError, Lowering, LoweringBuilder, Spelling,
    lower_dag,
};
use unpopped::cfamily::dtype_tag;
use unpopped::exec::ExecId;
use unpopped::ir::{DagNode, ExprDag, NodeId, ScalarExpr};
use unpopped::plan::{KernelPlan, Schedule};
use unpopped::types::Ty;
use unpopped_vocab::{ElementKind, TargetId};

use cast::Converter;
use family::Family;
pub use features::{MMA_SUBGROUP_SIZE, RequiredFeatures, mma_device_check, required_features};
use operands::Operands;
use ops::{Em, FloatOps, PlanIo, Temps, lo};
use rte::Rte;
use skeleton::declare;

/// The SPIR-V compute-shader backend. Lowers a [`KernelPlan`] to a SPIR-V module.
#[derive(Copy, Clone, Debug, Default)]
pub struct SpirV;

/// The workgroup size every emitted kernel declares (`LocalSize 256 1 1`).
pub const WORKGROUP_SIZE: u32 = 256;

/// Whether `dt` is spellable. **The one statement**: [`Backend::supports_dtype`] and
/// [`Backend::lower`] both call it. The target is not consulted: every dtype here is part of
/// Vulkan 1.1's mandatory shader model except `F64`, whose `shaderFloat64` feature the consumer
/// enables (named in the module docs), so there is no target field to read.
fn dtype_ok(dt: ElementKind, _target: TargetId) -> DtypeSupport {
    // 8/16/64-bit integers are kernel-only (`lower_kernel`): a plan still declines them.
    if Family::of(dt)
        .is_some_and(|f| !f.is_wide() && !f.is_narrow() && !f.is_half() && f != Family::Bf16)
    {
        DtypeSupport::Supported
    } else {
        DtypeSupport::Unsupported
    }
}

impl Backend for SpirV {
    fn name(&self) -> &str {
        "spirv"
    }
    fn lower_kernel(
        &self,
        kernel: &unpopped::kernel::KernelFn,
    ) -> Result<GeneratedKernel, LowerError> {
        if patent_decline::is_declined(kernel) {
            return Err(patent_decline::refuse_kernel(self.name(), kernel));
        }
        let resolved = vulkane_kernel_text::rewrite_statements(kernel)?;
        let kernel = &*resolved;
        // Integer and `F32` packed values stay `OpTypeVector` values where every use is spelled; any other
        // kernel's become scalars first.
        let scalarized = if vulkane_kernel_text::native_vector_kernel(kernel) {
            None
        } else {
            vulkane_kernel_text::scalarize(kernel)?
        };
        kernel::lower(scalarized.as_ref().unwrap_or(kernel))
    }
    fn provider(&self) -> &str {
        "vulkane"
    }

    /// Integer `Div`, `Rem` (the `Select` composition), `Shl`/`Shr` and `ConstInt` at `I32`/`U32`
    /// follow `docs/int-div-shift-semantics.md` (Unpopped ROADMAP E16): guarded divisor, masked
    /// count. Opting in opens the plan gate for them; the boundary vectors pin each guard.
    fn total_integer_ops(&self) -> bool {
        true
    }

    fn supports_dtype(&self, dtype: ElementKind, target: TargetId) -> DtypeSupport {
        dtype_ok(dtype, target)
    }

    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        if !dtype_ok(plan.dtype, plan.key.target).is_supported() {
            return Err(LowerError::UnsupportedDtype {
                dtype: plan.dtype,
                detail: format!(
                    "spirv backend v1 spells f32, f64, i32 and u32 only; {:?} is declined",
                    plan.dtype
                ),
            });
        }
        check_shape(plan)?;
        match plan.schedule {
            Schedule::Scalar => emit_scalar(plan),
            other => Err(LowerError::UnsupportedSchedule {
                detail: format!(
                    "spirv backend v1: the scalar contiguous Elementwise path only; got schedule {other:?}"
                ),
            }),
        }
    }
}

/// Lower function `entry` of a module with device calls (ROADMAP 8g). v1: `I32`/`U32` without views; callees take
/// scalars and flat buffers, have no allocation and at most one result. The entry point is named after the entry
/// function, as in [`Backend::lower_kernel`].
///
/// # Errors
///
/// [`LowerError::UnsupportedKernel`] naming what is not lowered.
pub fn lower_module(
    m: &unpopped::kernel::Module,
    entry: u32,
) -> Result<GeneratedKernel, LowerError> {
    if let Some(f) = m.fns.iter().find(|f| patent_decline::is_declined(f)) {
        return Err(patent_decline::refuse_kernel("spirv", f));
    }
    kernel::lower_module(m, entry)
}

/// Does the body read a runtime scalar `Param`? (v1 is parameterless.)
fn reads_param(body: &ScalarExpr) -> bool {
    let dag = ExprDag::from_expr(body);
    (0..dag.len()).any(|i| {
        let id = NodeId::try_from(i).expect("node count fits NodeId");
        matches!(dag.node(id), DagNode::Param(_))
    })
}

/// The plan shapes v1 emits: one output of the compute dtype, no runtime `Param`.
fn check_shape(plan: &KernelPlan<'_>) -> Result<(), LowerError> {
    if plan.n_outputs != 1 {
        return Err(LowerError::UnsupportedPlanShape {
            detail: format!(
                "spirv backend v1: single-output only; op '{}' has {} outputs",
                plan.op_name, plan.n_outputs
            ),
        });
    }
    if plan.out_dtype_of(0) != plan.dtype {
        return Err(LowerError::UnsupportedPlanShape {
            detail: format!(
                "spirv backend v1: uniform output dtype only; op '{}' stores {:?} from a {:?} compute",
                plan.op_name,
                plan.out_dtype_of(0),
                plan.dtype
            ),
        });
    }
    if reads_param(plan.body) {
        return Err(LowerError::UnsupportedPlanShape {
            detail: format!(
                "spirv backend v1: parameterless elementwise only; op '{}' reads a runtime scalar Param",
                plan.op_name
            ),
        });
    }
    Ok(())
}

/// The kernel-layer seams `lower_body` adds for a `KernelFn` expression: locals and execution ids.
pub(crate) struct KernelSeams<'a> {
    pub(crate) local: &'a dyn Fn(u32) -> Result<Spelling, LowerError>,
    pub(crate) exec: &'a dyn Fn(ExecId) -> Result<Spelling, LowerError>,
    pub(crate) tys: &'a [Ty],
    pub(crate) dtype: ElementKind,
}

/// `lowering` with the kernel-layer seams: locals, execution ids, local types, the compute dtype.
fn with_kernel_seams<'a>(
    lowering: LoweringBuilder<'a>,
    k: &KernelSeams<'a>,
) -> LoweringBuilder<'a> {
    lowering
        .local(k.local)
        .exec(k.exec)
        .local_types(k.tys)
        .compute_dtype(k.dtype)
}

/// Lower `body` through `lower_dag` with the SPIR-V spellers; returns the result id. `kernel` is
/// `Some` for a kernel-layer expression (locals, execution ids) and `None` for a plan body.
pub(crate) fn lower_body(
    em: &RefCell<Em>,
    body: &ScalarExpr,
    kernel: Option<&KernelSeams<'_>>,
) -> Result<Word, LowerError> {
    let acc = |k: u8| {
        let e = &mut *em.borrow_mut();
        e.io.load_input(&mut e.b, e.t, k)
    };
    let unary = |op, x: String| {
        let mut e = em.borrow_mut();
        let x = e.temps.resolve(&x);
        if let Some(no) = (Operands { em: &e }).refuse_operands(&[x]) {
            return Ok(no);
        }
        FloatOps { em: &mut e }.unary(op, x)
    };
    let binary = |op, a: String, b: String| {
        let mut e = em.borrow_mut();
        let (a, b) = (e.temps.resolve(&a), e.temps.resolve(&b));
        if let Some(no) = (Operands { em: &e }).refuse_binary_operands(op, a, b) {
            return Ok(no);
        }
        e.binary(op, a, b)
    };
    let arith = |op, a: String, b: String| {
        let mut e = em.borrow_mut();
        let (a, b) = (e.temps.resolve(&a), e.temps.resolve(&b));
        if let Some(no) = (Operands { em: &e }).refuse_operands(&[a, b]) {
            return Ok(no);
        }
        e.arith(op, a, b)
    };
    let select = |c: String, a: String, b: String| {
        let mut e = em.borrow_mut();
        let (c, a, b) = (
            e.temps.resolve(&c),
            e.temps.resolve(&a),
            e.temps.resolve(&b),
        );
        if let Some(no) = (Operands { em: &e }).refuse_operands(&[c, a, b]) {
            return Ok(no);
        }
        e.select(c, a, b)
    };
    let fma = |a: String, b: String, c: String| {
        let mut e = em.borrow_mut();
        let (a, b, c) = (
            e.temps.resolve(&a),
            e.temps.resolve(&b),
            e.temps.resolve(&c),
        );
        if let Some(no) = (Operands { em: &e }).refuse_operands(&[a, b, c]) {
            return Ok(no);
        }
        let t = e.t;
        e.fma(t, a, b, c)
    };
    let constant = |v: f64| Ok(em.borrow_mut().constant(v));
    let const_int = |v: i128, t: ElementKind| match i64::try_from(v) {
        Ok(v) => Ok(em.borrow_mut().constant_int(v, t)),
        Err(_) => Ok(Spelling::Declined(
            unpopped::backend::Decline::UnsupportedDtypeForOp {
                op: unpopped::backend::DeclinedOp::Integer,
                dtype: t,
                why: format!("ConstInt({v}, {t:?}) is outside the i64 range this emitter spells"),
            },
        )),
    };
    // The declaration half of hoisting: record the name, emit no text (the value is an SSA id).
    let temp = |_ctype: &str, name: &str, rhs: &str| {
        let mut e = em.borrow_mut();
        let w = e.temps.resolve(rhs);
        e.temps.insert(name, w);
        String::new()
    };
    let vector = |op, _: ElementKind, lanes: u8, args: Vec<String>| {
        let mut e = em.borrow_mut();
        let args: Vec<Word> = args.iter().map(|a| e.temps.resolve(a)).collect();
        e.vector(op, lanes, &args)
    };
    let lowering = Lowering::builder(&acc, &unary, &binary)
        .vector(&vector)
        .arith(&arith)
        .select(&select)
        .constant(&constant)
        .const_int(&const_int)
        .temp(&temp);
    let cast = |x: String, from: ElementKind, spec: unpopped::ir::CastSpec| {
        let mut e = em.borrow_mut();
        let x = e.temps.resolve(&x);
        Converter { em: &mut e }.cast(x, from, spec)
    };
    // The index arithmetic of a viewed kernel: wrapping 32-bit add, subtract and multiply. Anything else declines.
    let int_op = |op, t: ElementKind, args: Vec<String>| {
        let mut e = em.borrow_mut();
        let args: Vec<Word> = args.iter().map(|a| e.temps.resolve(a)).collect();
        e.index_arith(op, t, &args)
    };
    let lowering = if em.borrow().int_leaves {
        lowering.int_op(&int_op)
    } else {
        lowering
    };
    // Spelling a hoisted temporary needs no type name here (the `temp` seam emits no text).
    let type_name = |_t: ElementKind| Some(String::new());
    let lowering = match kernel {
        Some(k) => with_kernel_seams(lowering.cast(&cast).fma(&fma).type_name(&type_name), k),
        None => lowering,
    };
    let (prelude, root) = lower_dag(&ExprDag::from_expr(body), "spirv", &lowering.build())?;
    // The `temp` seam returns no text, so a prelude of empty lines is expected.
    debug_assert!(prelude.iter().all(String::is_empty), "no prelude text");
    Ok(em.borrow().temps.resolve(&root))
}

/// Emit the module for the scalar contiguous Elementwise path.
fn emit_scalar(plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
    let fam = Family::of(plan.dtype).expect("dtype_ok implies a family");
    let name = format!("unpopped_spirv_{}_{}", plan.op_name, dtype_tag(plan.dtype));
    let mut sk = declare(fam, usize::from(plan.n_inputs));

    let main = lo(sk
        .b
        .begin_function(sk.void, None, FunctionControl::NONE, sk.fn_ty))?;
    lo(sk.b.begin_block(None))?;
    let gvec = lo(sk.b.load(sk.vec3, None, sk.gid, None, []))?;
    let index = lo(sk.b.composite_extract(sk.u32_t, None, gvec, [0]))?;

    let (output, gid) = (sk.output, sk.gid);
    let em = RefCell::new(Em {
        b: sk.b,
        fam,
        dtype: plan.dtype,
        glsl: sk.glsl,
        t: sk.t,
        boolean: sk.boolean,
        io: PlanIo {
            zero_u32: sk.zero_u32,
            inputs: sk.inputs,
            index,
        },
        temps: Temps::default(),
        strict: false,
        int_leaves: false,
        rte: Rte::default(),
    });
    let root = lower_body(&em, plan.body, None)?;
    let mut e = em.into_inner();
    e.io.store_and_return(&mut e.b, e.t, output, root)?;

    declare_entry(&mut e.b, fam, main, gid, &name);
    let module = e.b.module();
    let source = module.disassemble();
    let words = module.assemble();
    Ok(GeneratedKernel::new(name, source).with_words(words))
}

/// The entry point, its workgroup size and (for floats) the denorm mode.
fn declare_entry(b: &mut Builder, fam: Family, main: Word, gid: Word, name: &str) {
    b.entry_point(ExecutionModel::GLCompute, main, name, [gid]);
    b.execution_mode(main, ExecutionMode::LocalSize, [WORKGROUP_SIZE, 1, 1]);
    if fam.is_float() {
        let width = if fam == Family::F64 { 64 } else { 32 };
        b.execution_mode(main, ExecutionMode::DenormPreserve, [width]);
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod kernel_bf16_tests;
#[cfg(test)]
mod kernel_cast_tests;
#[cfg(test)]
mod kernel_float_tests;
#[cfg(test)]
mod kernel_fp8_tests;
#[cfg(test)]
mod kernel_half_tests;
#[cfg(test)]
mod kernel_narrow_tests;
#[cfg(test)]
mod kernel_tests;
#[cfg(test)]
mod kernel_wide_tests;
