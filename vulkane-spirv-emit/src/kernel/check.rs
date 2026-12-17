// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checks that decide whether this slice can lower a kernel, before any id is allocated.

use unpopped::backend::LowerError;
use unpopped::exec::{Extent, MemorySpace};
use unpopped::kernel::{KernelFn, Param, ParamKind, check_kernel};
use unpopped_vocab::ElementKind;

use super::refuse;
use crate::family::Family;

/// Whether this slice can lower `kernel`: the dtype family, launch block and grid, or a decline.
pub(super) fn check_scope(kernel: &KernelFn) -> Result<(Family, [u32; 3], [u32; 3]), LowerError> {
    check_kernel(kernel).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_kernel refused kernel `{}`: {e:?}", kernel.name),
    })?;
    checked_scope(kernel)
}

/// [`check_scope`] for a kernel the IR checker has already accepted (a module's entry, by `check_module`).
pub(super) fn checked_scope(kernel: &KernelFn) -> Result<(Family, [u32; 3], [u32; 3]), LowerError> {
    let fam = match Family::of(kernel.compute) {
        Some(f) if !f.is_narrow() => f,
        _ => {
            return Err(refuse(
                kernel,
                format!(
                    "v1 lowers F16, Bf16, F32, F64, I32, U32, I64 and U64 kernels only; compute dtype is {:?}",
                    kernel.compute
                ),
            ));
        }
    };
    let Some(launch) = kernel.launch.as_ref() else {
        return Err(refuse(
            kernel,
            "a kernel without a launch shape has no workgroup size",
        ));
    };
    if launch.grid_dims.is_some() {
        return Err(refuse(kernel, "a parameter-dependent grid is not lowered"));
    }
    check_subgroup_range(kernel, launch)?;
    check_allocs(kernel, fam)?;
    super::mma::check(kernel, fam)?;
    check_params_and_locals(kernel, fam)?;
    Ok((fam, launch.block, launch.grid))
}

/// Whether a buffer element or local of type `elem` may appear in a kernel computing at `fam`: the
/// compute dtype itself, an 8/16-bit integer (reached by a `Cast`), and in a float kernel also the
/// other float width and the 32-bit integers (the operands and results of a conversion).
fn storage_ok(fam: Family, elem: ElementKind) -> bool {
    let Some(f) = Family::of(elem) else {
        return false;
    };
    if fam == Family::Bf16 {
        // Only its own values and the 32-bit integers of loop counters: no `Bf16` conversion is lowered.
        return matches!(f, Family::Bf16 | Family::I32 | Family::U32);
    }
    if f == Family::Bf16 {
        return false;
    }
    if f.is_fp8() {
        // Only an `F32` kernel converts them (`fp8.rs`).
        return fam == Family::F32;
    }
    f == fam
        || f.is_narrow()
        || (fam.is_float() && (f.is_float() || matches!(f, Family::I32 | Family::U32)))
}

/// The float widths a float kernel uses (compute dtype, and any `F32`/`F64` buffer or local), each
/// needing its float controls and, at 64, `Float64`.
pub(super) fn float_widths(kernel: &KernelFn, fam: Family) -> Vec<u32> {
    let mut widths = vec![fam.compute_bits()];
    let elems = kernel
        .params
        .iter()
        .filter_map(|p| match &p.kind {
            ParamKind::Buffer { elem, .. } => Some(*elem),
            _ => None,
        })
        .chain(kernel.locals.iter().map(|l| l.elem))
        .chain(kernel.allocs.iter().map(|a| a.elem));
    for f in elems.filter_map(Family::of).filter(|f| f.is_float()) {
        if !widths.contains(&f.compute_bits()) {
            widths.push(f.compute_bits());
        }
    }
    widths.sort_unstable();
    widths
}

/// A subgroup size range must hold a size a Vulkan device can have: a power of two from 1 to 128.
/// SPIR-V for Vulkan cannot pin the size (the host does, with `required_subgroup_size` from the
/// launch's range), so a range no device could satisfy is refused here by name.
fn check_subgroup_range(
    kernel: &KernelFn,
    launch: &unpopped::exec::LaunchShape,
) -> Result<(), LowerError> {
    let Some(sg) = launch.subgroup else {
        return Ok(());
    };
    let possible = sg.min >= 1 && (sg.min..=sg.max.min(128)).any(u32::is_power_of_two);
    if possible {
        return Ok(());
    }
    Err(refuse(
        kernel,
        format!(
            "the required subgroup size range {}..={} holds no power of two up to 128, so no Vulkan device can run it",
            sg.min, sg.max
        ),
    ))
}

/// The index of the scalar parameter that declares `local`, when its type is the compute dtype.
pub(super) fn extent_param(kernel: &KernelFn, local: u32, fam: Family) -> Option<usize> {
    if fam.is_half() || fam == Family::Bf16 {
        // An extent is a `u32` specialization constant reached by a bitcast, which a half cannot be.
        return None;
    }
    kernel.params.iter().position(|p| {
        matches!(&p.kind, ParamKind::Scalar { ty, local: l }
            if *l == local && Family::of(*ty) == Some(fam))
    })
}

/// Whether a static array of `elem` may sit in a kernel computing at the float family `fam` although `elem` is not the
/// compute dtype: an `F16` or `F32` array in an `F16` or `F32` kernel (the other of the two widths).
fn other_float_elem(fam: Family, elem: ElementKind) -> bool {
    matches!(fam, Family::F16 | Family::F32)
        && matches!(Family::of(elem), Some(Family::F16 | Family::F32))
}

/// Every allocation must be a shared array of the compute dtype (or, in an `F16` or `F32` kernel, of the other of
/// those two float types) whose extent is static or is a
/// scalar parameter of the compute dtype (lowered as a specialization constant).
pub(super) fn check_allocs(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    for a in &kernel.allocs {
        match (a.space, a.extent) {
            (MemorySpace::Shared | MemorySpace::Private, Extent::Static(_))
                if Family::of(a.elem) == Some(fam) || other_float_elem(fam, a.elem) => {}
            (MemorySpace::Constant, _) => {
                return Err(refuse(
                    kernel,
                    format!(
                        "allocation `{}` is in the Constant space, which an allocation cannot initialise (ROADMAP 8k: a constant table needs an initialiser the IR does not carry)",
                        a.name
                    ),
                ));
            }
            (MemorySpace::Tile, _) => {
                return Err(refuse(
                    kernel,
                    format!(
                        "allocation `{}` is in the Tile space (unpopped 0.62), which is declined by name until the tile statements are lowered (ROADMAP row 8j)",
                        a.name
                    ),
                ));
            }
            (MemorySpace::Shared, Extent::Param(l))
                if Family::of(a.elem) == Some(fam) && extent_param(kernel, l, fam).is_some() => {}
            (MemorySpace::Shared, Extent::Param(l)) => {
                return Err(refuse(
                    kernel,
                    format!(
                        "allocation `{}` has a dynamic extent from local {l}, which is no scalar parameter of the compute dtype",
                        a.name
                    ),
                ));
            }
            _ => {
                return Err(refuse(
                    kernel,
                    format!(
                        "allocation `{}` is not a static shared array of the compute dtype",
                        a.name
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Whether some shared allocation takes its extent from the scalar parameter declaring `local`.
fn sizes_array(kernel: &KernelFn, local: u32) -> bool {
    kernel
        .allocs
        .iter()
        .any(|a| a.extent == Extent::Param(local))
}

/// Whether `kernel` is addressed through views: it has a scalar parameter that sizes no shared array (the lifted
/// elementwise kernels' extents). Its scalars, strides and base offsets then live in a params block.
pub(super) fn viewed(kernel: &KernelFn) -> bool {
    kernel.params.iter().any(|p| match &p.kind {
        ParamKind::Scalar { local, .. } => !sizes_array(kernel, *local),
        ParamKind::Struct { .. } => true,
        _ => false,
    })
}

/// A viewed kernel: 32/64-bit float or 32-bit integer compute, ranked buffers, `I32`/`U32` scalars, no sized array.
fn check_viewed(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    if !matches!(fam, Family::F32 | Family::F64 | Family::I32 | Family::U32) {
        return Err(refuse(
            kernel,
            format!("a scalar parameter is not lowered in a {fam:?} kernel"),
        ));
    }
    for p in &kernel.params {
        let ok = match &p.kind {
            ParamKind::Buffer { elem, rank, .. } => rank.is_some() && storage_ok(fam, *elem),
            ParamKind::Scalar { ty, local } => {
                matches!(ty, ElementKind::I32 | ElementKind::U32)
                    && !sizes_array(kernel, *local)
                    && usize::try_from(*local)
                        .ok()
                        .and_then(|l| kernel.locals.get(l))
                        .is_some_and(|l| l.elem == *ty)
            }
            // A struct of `I32`/`U32` scalar fields: each field is a scalar parameter of the params block.
            ParamKind::Struct { fields } => {
                !fields.is_empty()
                    && fields.iter().all(|f| {
                        matches!(f.ty, ElementKind::I32 | ElementKind::U32)
                            && !sizes_array(kernel, f.local)
                            && usize::try_from(f.local)
                                .ok()
                                .and_then(|l| kernel.locals.get(l))
                                .is_some_and(|l| l.elem == f.ty)
                    })
            }
            _ => false,
        };
        if !ok {
            return Err(refuse(
                kernel,
                format!(
                    "parameter `{}` is not lowered beside a scalar parameter: only a ranked buffer or an I32/U32 scalar is",
                    p.name
                ),
            ));
        }
    }
    Ok(())
}

/// One parameter: a buffer of the compute dtype, or an extent scalar of it.
fn check_param(kernel: &KernelFn, p: &Param, fam: Family) -> Result<(), LowerError> {
    match &p.kind {
        ParamKind::Buffer { elem, .. } if storage_ok(fam, *elem) => Ok(()),
        ParamKind::Buffer { elem, .. } => Err(refuse(
            kernel,
            format!(
                "buffer `{}` has element {elem:?}, not the compute dtype",
                p.name
            ),
        )),
        ParamKind::Scalar { local, .. }
            if sizes_array(kernel, *local) && extent_param(kernel, *local, fam).is_some() =>
        {
            Ok(())
        }
        _ => Err(refuse(
            kernel,
            format!(
                "parameter `{}` is not lowered: only a buffer, or a scalar of the compute dtype that sizes a shared array (a specialization constant), is",
                p.name
            ),
        )),
    }
}

/// Whether `elem` is a 64-bit local of a 32-bit integer kernel: an element index wider than the data (ROADMAP 8h).
fn wide_index(fam: Family, elem: ElementKind) -> bool {
    matches!(fam, Family::I32 | Family::U32) && Family::of(elem).is_some_and(Family::is_wide)
}

/// Whether `kernel` has such a local, so its 64-bit index arithmetic is lowered.
pub(super) fn has_wide_index(kernel: &KernelFn, fam: Family) -> bool {
    kernel.locals.iter().any(|l| wide_index(fam, l.elem))
}

/// Whether `elem` is the 32-bit integer of the other signedness than a 32-bit integer kernel's: the value of a type
/// pun (ROADMAP 8h). Of the operators, only the index add, subtract and multiply take it; a `Cast` reaches the compute
/// dtype.
fn other_sign(fam: Family, elem: ElementKind) -> bool {
    matches!(
        (fam, elem),
        (Family::I32, ElementKind::U32) | (Family::U32, ElementKind::I32)
    )
}

/// Whether `kernel` has such a local.
pub(super) fn has_other_sign(kernel: &KernelFn, fam: Family) -> bool {
    kernel.locals.iter().any(|l| other_sign(fam, l.elem))
}

/// Every parameter must be a buffer of the compute dtype or an extent scalar, every local a scalar of the dtype
/// (or a [`wide_index`], or the [`other_sign`] integer).
pub(super) fn check_params_and_locals(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    let viewed = viewed(kernel);
    if viewed {
        check_viewed(kernel, fam)?;
    } else {
        for p in &kernel.params {
            check_param(kernel, p, fam)?;
        }
    }
    let vectors = vulkane_kernel_text::native_vector_kernel(kernel);
    for (i, l) in kernel.locals.iter().enumerate() {
        // A viewed integer kernel's loop counters and extents are 32-bit integers of either sign.
        let counter = viewed && matches!(l.elem, ElementKind::I32 | ElementKind::U32);
        let fits = counter
            || wide_index(fam, l.elem)
            || other_sign(fam, l.elem)
            || storage_ok(fam, l.elem)
            || (l.elem == ElementKind::Bool && matches!(fam, Family::I32 | Family::U32));
        if (l.lanes != 1 && !vectors) || !fits {
            return Err(refuse(
                kernel,
                format!("local {i} is not a scalar of the compute dtype"),
            ));
        }
    }
    Ok(())
}
