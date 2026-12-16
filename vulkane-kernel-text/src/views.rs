// SPDX-License-Identifier: MIT OR Apache-2.0
//! Viewed kernels: a scalar parameter that sizes no array, so buffers are read through strides and a base offset.
//!
//! Buffers take dense bindings in parameter order and one uniform block follows them, with fields in parameter order:
//! `p<i>` for a scalar, `p<i>_<k>` for field `k` of a struct parameter, `b<i>_stride0 ..` then `b<i>_base` (`i64`) for a buffer: the layout `vulkane-spirv-emit` and
//! `vulkane-hlsl-emit` state. **No bounds check is emitted.** The device needs `shaderInt64`.

use unpopped::exec::Extent;
use unpopped::kernel::{KernelFn, ParamKind};
use unpopped::kernel_interface::{Binding, KernelInterface, ParamsBlock, ParamsBlockField};
use unpopped_vocab::ElementKind;

/// Whether `kernel` is a viewed one this walker can lower: a 32-bit compute dtype, ranked buffers, at least one
/// scalar parameter, and every scalar an `I32`/`U32` that sizes no array.
fn viewed(kernel: &KernelFn) -> bool {
    use ElementKind::{F32, I32, U32};
    let mut scalars = 0;
    let fits = kernel.params.iter().all(|p| match &p.kind {
        ParamKind::Buffer { rank, .. } => rank.is_some(),
        ParamKind::Scalar { ty, local } => {
            scalars += 1;
            matches!(ty, I32 | U32)
                && kernel
                    .allocs
                    .iter()
                    .all(|a| a.extent != Extent::Param(*local))
        }
        // A struct of scalar fields is a run of scalar parameters in the params block, in field order.
        ParamKind::Struct { fields } => {
            scalars += 1;
            !fields.is_empty()
                && fields.iter().all(|f| {
                    matches!(f.ty, I32 | U32)
                        && kernel
                            .allocs
                            .iter()
                            .all(|a| a.extent != Extent::Param(f.local))
                })
        }
        _ => false,
    });
    fits && scalars > 0 && matches!(kernel.compute, I32 | U32 | F32)
}

/// The launch interface of a viewed kernel (the bindings and the params block's layout), or `None` for any other.
#[must_use]
pub fn view_interface(kernel: &KernelFn) -> Option<KernelInterface> {
    if !viewed(kernel) {
        return None;
    }
    let mut fields = Vec::new();
    let mut buffers = Vec::new();
    for (i, p) in kernel.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Buffer { rank, .. } => {
                buffers.push(i);
                for d in 0..(*rank)? {
                    fields.push((format!("b{i}_stride{d}"), ElementKind::I64));
                }
                fields.push((format!("b{i}_base"), ElementKind::I64));
            }
            ParamKind::Scalar { ty, .. } => fields.push((format!("p{i}"), *ty)),
            ParamKind::Struct { fields: fs } => {
                for (k, f) in fs.iter().enumerate() {
                    fields.push((format!("p{i}_{k}"), f.ty));
                }
            }
            _ => return None,
        }
    }
    let mut block = ParamsBlock::new(0, 1);
    let (mut offset, mut align) = (0u32, 1u32);
    for (name, ty) in fields {
        let size = if ty == ElementKind::I64 { 8 } else { 4 };
        offset = offset.next_multiple_of(size);
        block = block.with_field(ParamsBlockField::new(name, offset, ty));
        offset += size;
        align = align.max(size);
    }
    block.size = offset.next_multiple_of(align);
    block.align = align;
    let mut iface = KernelInterface::of(kernel)
        .with_params_block(block)
        .with_fidelity_note(
            "params block holds i64 strides/bases: needs shaderInt64; no bounds check is emitted",
        );
    for (slot, i) in buffers.into_iter().enumerate() {
        iface = iface.with_binding(Binding::new(i, 0, u32::try_from(slot).ok()?));
    }
    Some(iface)
}
