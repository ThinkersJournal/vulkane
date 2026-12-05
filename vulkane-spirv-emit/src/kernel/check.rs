// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checks that decide whether this slice can lower a kernel, before any id is allocated.

use unpopped::backend::LowerError;
use unpopped::exec::{Extent, MemorySpace};
use unpopped::kernel::{KernelFn, Param, ParamKind, check_kernel};

use super::refuse;
use crate::family::Family;

/// Whether this slice can lower `kernel`: the dtype family, launch block and grid, or a decline.
pub(super) fn check_scope(kernel: &KernelFn) -> Result<(Family, [u32; 3], [u32; 3]), LowerError> {
    check_kernel(kernel).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_kernel refused kernel `{}`: {e:?}", kernel.name),
    })?;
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
    check_params_and_locals(kernel, fam)?;
    Ok((fam, launch.block, launch.grid))
}

/// Whether a buffer element or local of type `elem` may appear in a kernel computing at `fam`: the
/// compute dtype itself, an 8/16-bit integer (reached by a `Cast`), and in a float kernel also the
/// other float width and the 32-bit integers (the operands and results of a conversion).
fn storage_ok(fam: Family, elem: unpopped_vocab::ElementKind) -> bool {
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
        .chain(kernel.locals.iter().map(|l| l.elem));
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

/// Every allocation must be a shared array of the compute dtype whose extent is static or is a
/// scalar parameter of the compute dtype (lowered as a specialization constant).
pub(super) fn check_allocs(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    for a in &kernel.allocs {
        match (a.space, a.extent) {
            (MemorySpace::Shared | MemorySpace::Private, Extent::Static(_))
                if Family::of(a.elem) == Some(fam) => {}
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

/// Every parameter must be a buffer of the compute dtype or an extent scalar, every local a scalar of the dtype.
pub(super) fn check_params_and_locals(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    for p in &kernel.params {
        check_param(kernel, p, fam)?;
    }
    for (i, l) in kernel.locals.iter().enumerate() {
        let fits = storage_ok(fam, l.elem);
        if l.lanes != 1 || !fits {
            return Err(refuse(
                kernel,
                format!("local {i} is not a scalar of the compute dtype"),
            ));
        }
    }
    Ok(())
}
