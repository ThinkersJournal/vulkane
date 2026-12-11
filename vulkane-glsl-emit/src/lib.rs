// SPDX-License-Identifier: MIT OR Apache-2.0
//! IR to GLSL compute-shader lowering for [Unpopped](https://crates.io/crates/unpopped).
//!
//! Vulkane owns GLSL in the CireSnave ecosystem. [`Glsl`] lowers a kernel-layer
//! [`KernelFn`] to GLSL 4.50 through the shared walker in
//! `vulkane-kernel-text` (ROADMAP rows 8a, 8b, 8g); this crate supplies only the GLSL spellings (the
//! [`Dialect`](vulkane_kernel_text::Dialect)).
//!
//! ## Shape of the output
//!
//! `#version 450`, a `layout(local_size_x = .., ..) in;` line, one `layout(std430, set = 0, binding = N)
//! buffer` block per parameter (`readonly` for a `Read` buffer, `writeonly` for a `Write` one) named
//! `b<N>` holding `data[]`, `shared T a<K>[N];` per allocation, and `void main()` with the locals
//! declared at its top. The entry is `main`, as GLSL requires: [`GeneratedKernel::name`] is the
//! kernel's own name.
//!
//! ## Barriers and fences
//!
//! `Barrier { Block }` is `memoryBarrierShared(); memoryBarrierBuffer(); barrier();`: GLSL's
//! `barrier()` orders execution only, so the memory barriers make it the full workgroup-and-buffer
//! barrier the SPIR-V emitter emits. `Barrier { Subgroup }` is `subgroupMemoryBarrier();
//! subgroupBarrier();` and adds `#extension GL_KHR_shader_subgroup_basic : enable`. A `Fence` is
//! `groupMemoryBarrier()` (block), `memoryBarrier()` (device) or `subgroupMemoryBarrier()`; GLSL
//! has no memory order on them, so **every `MemoryOrder` collapses to the one full fence**: stronger
//! than asked, never weaker. A device or cluster barrier is a typed decline.
//!
//! ## 64-bit integers
//!
//! An `I64`/`U64` kernel is spelled `int64_t`/`uint64_t` with `#extension GL_ARB_gpu_shader_int64 :
//! require` (literals `5l`/`5ul`), shift counts masked at 63, and an execution id kept the `u32` the
//! IR types it as and carried to the dtype by a wrapping `Cast` (`int64_t(x)`). A buffer index is
//! narrowed to `int` (GLSL indexes with 32 bits; elements must be below 2^31). The device must have `shaderInt64`: the host's
//! check, as for SPIR-V. A specialization-constant extent and integer division are typed declines
//! (the shared walker lowers no `Div`).
//!
//! A 64-bit kernel with an atomic also declares `GL_EXT_shader_atomic_int64`; `atomicAdd`/`Min`/`Max`/
//! `And`/`Or`/`Xor`/`Exchange`/`CompSwap` are relaxed only, as at 32 bits. The device must have
//! `shaderBufferInt64Atomics` for a buffer and `shaderSharedInt64Atomics` for a workgroup array: the
//! host's check, not the module's.
//!
//! ## Scalar parameters and strided views
//!
//! A 32-bit kernel (`I32`, `U32`, `F32`) with an `I32`/`U32` scalar parameter that sizes no array reads its ranked
//! buffers through strides and a base offset from a uniform block `params`, after the buffers' dense bindings; the
//! layout is in `GeneratedKernel::interface`. No bounds check is emitted and the device needs `shaderInt64`.
//!
//! ## Floats
//!
//! An `F32` kernel is spelled `float`, an `F64` kernel `double` (`#extension GL_ARB_gpu_shader_fp64 :
//! require`, literals `1.5lf`; the host needs `shaderFloat64`), with `DenormPreserve` and
//! `SignedZeroInfNanPreserve` at the kernel's width
//! declared through `GL_EXT_spirv_intrinsics`. Every local and every value stored is `precise`, so
//! glslang decorates the contributing adds, subtracts and multiplies `NoContraction` (a driver may not
//! fuse `a * b + a`). Lowered: `Add`/`Sub`/`Mul` (correctly rounded in Vulkan), the six compares,
//! NaN-propagating `Max`/`Min`, `Neg`/`Abs`/`Sqr`/`Floor`/`Ceil`/`Trunc`/`Round` and `Select`, over
//! buffers and workgroup arrays of `float`; indices are the `u32` execution ids. Declined by name: `Div`,
//! `Sqrt`, `Recip`, `Rsqrt` and the transcendentals (their Vulkan bound is looser than the contract
//! tier, the table of `vulkane-spirv-emit`), a `Cast` outside `I32`/`U32`/`F32`/`F64` (and `F32`<->`F64`, one float width per kernel; in an `F16`
//! kernel `F16` converts to and from `I32`/`U32`), control flow (its test is an integer one) and
//! atomics other than those below.
//!
//! Float atomics: an `F32` or `F64` kernel lowers `AtomicRmw` `Add` and
//! `Exchange` (`GL_EXT_shader_atomic_float`, relaxed only). The device needs
//! `VK_EXT_shader_atomic_float` and the matching add or exchange feature: the host's check. Float
//! `Min`/`Max`, compare-exchange and `F16` atomics stay declined.
//!
//! `Fma` in an `F16`, `F32` or `F64` kernel, scalar and packed, is `OpFmaKHR` (`SPV_KHR_fma`, through
//! `GL_EXT_spirv_intrinsics`): one rounding. The host enables `VK_KHR_shader_fma` and the width's `shaderFmaFloat*`.
//!
//! The plan path (`Backend::lower`) is not implemented: this emitter lowers kernels only.
//!
//! A `Bf16` kernel holds buffer elements as `uint16_t`, computes in `float` and rounds back to bfloat16 (ties to even)
//! in a shader function after each operation, as `vulkane-spirv-emit` does; the host needs `shaderInt16`,
//! `storageBuffer16BitAccess` and the 32-bit `DenormPreserve`, `SignedZeroInfNanPreserve` and `RoundingModeRTE` float
//! controls. Casts and atomics at `Bf16` are declined.

mod dialect;
mod fp8;

use unpopped::backend::{Backend, DtypeSupport, GeneratedKernel, LowerError};
use unpopped::kernel::{Block, KernelFn, Module, Stmt};
use unpopped::plan::KernelPlan;
use unpopped_vocab::{ElementKind, TargetId};

pub use dialect::Glsl;

/// Whether any statement (at any depth) is an atomic.
fn has_atomic(block: &Block) -> bool {
    block.0.iter().any(|s| match s {
        Stmt::AtomicRmw { .. } | Stmt::AtomicCas { .. } => true,
        Stmt::If { then, els, .. } => has_atomic(then) || has_atomic(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_atomic(body),
        _ => false,
    })
}

/// Lower function `entry` of a module with device calls (ROADMAP 8g). v1: `I32`/`U32`, callees take scalars and flat buffers.
///
/// # Errors
///
/// [`LowerError::UnsupportedKernel`] naming what is not lowered.
pub fn lower_module(m: &Module, entry: u32) -> Result<GeneratedKernel, LowerError> {
    let text = dialect::Text {
        // A module function declines packed locals, so there are none to declare.
        lanes: Vec::new(),
        index64: false,
        wide: false,
        signed: false,
        float: false,
        double: false,
        half: false,
        bf16: false,
        atomics64: false,
        float_atomics: false,
        params: None,
    };
    let mut generated = vulkane_kernel_text::lower_module(&text, m, entry)?;
    dialect::declare_printf(&mut generated.source);
    Ok(generated)
}

impl Backend for Glsl {
    fn name(&self) -> &str {
        "glsl"
    }
    fn provider(&self) -> &str {
        "vulkane"
    }
    fn supports_dtype(&self, dtype: ElementKind, _target: TargetId) -> DtypeSupport {
        match dtype {
            ElementKind::I32
            | ElementKind::U32
            | ElementKind::I64
            | ElementKind::U64
            | ElementKind::F16
            | ElementKind::Bf16
            | ElementKind::F32
            | ElementKind::F64 => DtypeSupport::Supported,
            _ => DtypeSupport::Unsupported,
        }
    }
    fn lower(&self, plan: &KernelPlan<'_>) -> Result<GeneratedKernel, LowerError> {
        Err(LowerError::UnsupportedSchedule {
            detail: format!(
                "glsl backend: the kernel layer only; the plan path is not implemented (op `{}`)",
                plan.op_name
            ),
        })
    }
    fn lower_kernel(&self, kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
        let resolved = vulkane_kernel_text::rewrite_statements(kernel)?;
        let kernel = &*resolved;
        let wide = matches!(kernel.compute, ElementKind::I64 | ElementKind::U64);
        let signed = matches!(kernel.compute, ElementKind::I64);
        let float = matches!(
            kernel.compute,
            ElementKind::F16 | ElementKind::Bf16 | ElementKind::F32 | ElementKind::F64
        );
        let index64 = matches!(kernel.compute, ElementKind::I32 | ElementKind::U32)
            && kernel
                .locals
                .iter()
                .any(|l| matches!(l.elem, ElementKind::I64 | ElementKind::U64));
        let mut text = dialect::Text {
            lanes: Vec::new(),
            index64,
            wide,
            signed,
            float,
            double: kernel.compute == ElementKind::F64,
            half: kernel.compute == ElementKind::F16,
            bf16: kernel.compute == ElementKind::Bf16,
            atomics64: wide && has_atomic(&kernel.body),
            float_atomics: matches!(kernel.compute, ElementKind::F32 | ElementKind::F64)
                && has_atomic(&kernel.body),
            params: vulkane_kernel_text::view_interface(kernel).and_then(|i| i.params_block),
        };
        // Only a kernel the walker keeps as vectors declares them; a scalarized one is all scalars.
        if vulkane_kernel_text::Dialect::native_vectors(&text)
            && vulkane_kernel_text::native_vector_kernel(kernel)
        {
            text.lanes = kernel.locals.iter().map(|l| l.lanes).collect();
        }
        let mut generated = vulkane_kernel_text::lower_kernel(&text, kernel)?;
        dialect::declare_fma(&mut generated.source, &text);
        dialect::declare_printf(&mut generated.source);
        Ok(generated)
    }
}
