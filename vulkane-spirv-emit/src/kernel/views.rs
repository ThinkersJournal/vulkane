// SPDX-License-Identifier: MIT OR Apache-2.0
//! Viewed kernels: `Place::Logical` means "through the view", element `base + sum(coord_d * stride_d)` in `i64`.
//!
//! Buffers take dense bindings in parameter order and one uniform block follows them. Its fields are in parameter order:
//! `p<i>` for a scalar, `b<i>_stride0 .. b<i>_stride<rank-1>` then `b<i>_base` (`i64`) for a buffer, each at the next
//! offset aligned to its size: the layout `vulkane-hlsl-emit` states. **No bounds check is emitted**: the launcher
//! passes views that keep every access in range. The device needs `shaderInt64`.

use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{Decoration, StorageClass, Word};
use unpopped::backend::LowerError;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{KernelFn, ParamKind};
use unpopped::kernel_interface::{Binding, KernelInterface, ParamsBlock, ParamsBlockField};
use unpopped_vocab::ElementKind;

use super::{Memory, refuse};
use crate::family::Family;
use crate::ops::lo;

/// `(name, type)` of every field of the params block, in order.
fn fields(kernel: &KernelFn) -> Vec<(String, ElementKind)> {
    let mut out = Vec::new();
    for (i, p) in kernel.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Buffer { rank, .. } => {
                for d in 0..rank.expect("check_scope requires a rank") {
                    out.push((format!("b{i}_stride{d}"), ElementKind::I64));
                }
                out.push((format!("b{i}_base"), ElementKind::I64));
            }
            ParamKind::Scalar { ty, .. } => out.push((format!("p{i}"), *ty)),
            ParamKind::Struct { fields } => {
                for (k, f) in fields.iter().enumerate() {
                    out.push((format!("p{i}_{k}"), f.ty));
                }
            }
            _ => unreachable!("check_scope admits buffers and scalars only"),
        }
    }
    out
}

/// The layout of the params block.
fn layout(kernel: &KernelFn) -> ParamsBlock {
    let mut block = ParamsBlock::new(0, 1);
    let (mut offset, mut align) = (0u32, 1u32);
    for (name, ty) in fields(kernel) {
        let size = if ty == ElementKind::I64 { 8 } else { 4 };
        offset = offset.next_multiple_of(size);
        block = block.with_field(ParamsBlockField::new(name, offset, ty));
        offset += size;
        align = align.max(size);
    }
    block.size = offset.next_multiple_of(align);
    block.align = align;
    block
}

/// The binding of each buffer parameter: dense slots in parameter order.
pub(super) fn slot(kernel: &KernelFn, param: usize) -> u32 {
    let before = kernel.params[..param]
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Buffer { .. }))
        .count();
    u32::try_from(before).expect("binding fits u32")
}

/// The launch interface: the bindings and the params block's layout.
pub(super) fn interface(kernel: &KernelFn) -> KernelInterface {
    let mut iface = KernelInterface::of(kernel)
        .with_params_block(layout(kernel))
        .with_fidelity_note(
            "params block holds i64 strides/bases: needs shaderInt64; no bounds check is emitted",
        );
    for (i, p) in kernel.params.iter().enumerate() {
        if matches!(p.kind, ParamKind::Buffer { .. }) {
            iface = iface.with_binding(Binding::new(i, 0, slot(kernel, i)));
        }
    }
    iface
}

/// The declared params block: its variable and `(name, type id)` per member.
pub(super) struct Params {
    var: Word,
    members: Vec<(String, Word)>,
}

/// Declare the uniform block after the buffers.
pub(super) fn declare(b: &mut Builder, kernel: &KernelFn) -> Params {
    let block = layout(kernel);
    let members: Vec<(String, Word)> = block
        .fields
        .iter()
        .map(|f| {
            let ty = match f.ty {
                ElementKind::I64 => b.type_int(64, 1),
                ElementKind::I32 => b.type_int(32, 1),
                _ => b.type_int(32, 0),
            };
            (f.name.clone(), ty)
        })
        .collect();
    let st = b.type_struct(members.iter().map(|m| m.1).collect::<Vec<_>>());
    b.decorate(st, Decoration::Block, []);
    for (m, f) in block.fields.iter().enumerate() {
        let m = u32::try_from(m).expect("member fits u32");
        b.member_decorate(st, m, Decoration::Offset, [Operand::LiteralBit32(f.offset)]);
    }
    let ptr = b.type_pointer(None, StorageClass::Uniform, st);
    let var = b.variable(ptr, None, StorageClass::Uniform, None);
    let buffers = u32::try_from(
        kernel
            .params
            .iter()
            .filter(|p| matches!(p.kind, ParamKind::Buffer { .. }))
            .count(),
    )
    .expect("binding fits u32");
    b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(buffers)]);
    Params { var, members }
}

impl Params {
    /// Load the member called `name`.
    pub(super) fn load(
        &self,
        b: &mut Builder,
        u32_t: Word,
        name: &str,
    ) -> Result<Word, LowerError> {
        let (m, ty) = self
            .members
            .iter()
            .enumerate()
            .find_map(|(m, (n, ty))| (n == name).then_some((m, *ty)))
            .expect("a field of this kernel's block");
        let index = b.constant_bit32(u32_t, u32::try_from(m).expect("member fits u32"));
        let ptr_t = b.type_pointer(None, StorageClass::Uniform, ty);
        let ptr = lo(b.access_chain(ptr_t, None, self.var, [index]))?;
        lo(b.load(ty, None, ptr, None, []))
    }
}

impl Memory<'_, '_> {
    /// The `i64` element offset of `coords` through the view of `buffer`.
    pub(super) fn view_offset(
        &self,
        params: &Params,
        buffer: u32,
        coords: &[ScalarExpr],
    ) -> Result<Word, LowerError> {
        let long = self.kc.em.borrow_mut().b.type_int(64, 1);
        let base = format!("b{buffer}_base");
        let mut offset = params.load(
            &mut self.kc.em.borrow_mut().b,
            self.kc.builtins.u32_t,
            &base,
        )?;
        for (d, c) in coords.iter().enumerate() {
            let elem = self.kc.elem_of(c)?;
            let signed = match Family::of(elem) {
                Some(Family::I32) => true,
                Some(Family::U32) => false,
                _ => return Err(refuse(self.kc.kernel, format!("a {elem:?} coordinate"))),
            };
            let x = self.kc.expr(c)?;
            let mut e = self.kc.em.borrow_mut();
            let x = if signed {
                lo(e.b.s_convert(long, None, x))?
            } else {
                let ulong = e.b.type_int(64, 0);
                let wide = lo(e.b.u_convert(ulong, None, x))?;
                lo(e.b.bitcast(long, None, wide))?
            };
            let name = format!("b{buffer}_stride{d}");
            let stride = params.load(&mut e.b, self.kc.builtins.u32_t, &name)?;
            let step = lo(e.b.i_mul(long, None, x, stride))?;
            offset = lo(e.b.i_add(long, None, offset, step))?;
        }
        Ok(offset)
    }
}
