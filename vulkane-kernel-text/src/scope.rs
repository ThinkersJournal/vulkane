// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checks that decide whether the walker can lower a kernel, before any text is written.

use std::collections::BTreeSet;

use unpopped::backend::LowerError;
use unpopped::exec::{Extent, MemorySpace};
use unpopped::kernel::{BufferRole, KernelFn, ParamKind, Place, Stmt, check_kernel};
use unpopped_vocab::ElementKind;

use crate::dialect::{Decl, Dialect, Layout, is_fp8};

/// What the checks learned about a kernel.
#[derive(Debug)]
pub(crate) struct Scope {
    pub(crate) signed: bool,
    /// An integer kernel holding 8- or 16-bit buffers or locals (a wrapping `Cast` reaches them).
    pub(crate) narrow: bool,
    /// An `F32` or `F64` kernel (`signed` is then false and only used for the execution ids).
    pub(crate) float: bool,
    /// A viewed kernel ([`crate::view_interface`]) in a dialect that spells one.
    pub(crate) viewed: bool,
    /// A 32-bit integer kernel with a 64-bit local, in a dialect that spells one.
    pub(crate) index64: bool,
    /// A 32-bit integer kernel with a local of the other signedness (a type pun's value), in a dialect that spells one.
    pub(crate) other_sign: bool,
    pub(crate) block: [u32; 3],
    pub(crate) grid: [u32; 3],
    pub(crate) buffers: Vec<Decl>,
    pub(crate) shared: Vec<Decl>,
    pub(crate) subgroup: bool,
    /// The widths of the rounding float conversions the body did (filled while it is written).
    pub(crate) rte: std::cell::RefCell<BTreeSet<u32>>,
    /// The names (`b0`, `a1`) of the buffers and arrays that are atomically typed.
    pub(crate) atomic: BTreeSet<String>,
    pub(crate) backend: &'static str,
}

/// A typed refusal of the kernel layer carrying `what`.
pub(crate) fn refuse(backend: &str, kernel: &KernelFn, what: impl std::fmt::Display) -> LowerError {
    LowerError::UnsupportedKernel {
        detail: format!("{backend} backend: {what} (kernel `{}`)", kernel.name),
    }
}

impl Scope {
    /// The prologue's view of this scope.
    pub(crate) fn layout(&self, kernel: &KernelFn) -> Layout {
        Layout {
            name: kernel.name.clone(),
            signed: self.signed,
            block: self.block,
            buffers: self.buffers.clone(),
            shared: self.shared.clone(),
            spec_locals: self
                .buffers
                .iter()
                .filter_map(|b| b.spec_local.map(|l| (l, b.name.clone())))
                .collect(),
            locals: kernel.locals.len(),
            local_elems: kernel
                .locals
                .iter()
                .map(|l| spelled(kernel, l.elem))
                .collect(),
            rte: self.rte.borrow().iter().copied().collect(),
            subgroup: self.subgroup,
        }
    }
}

/// The dtype of the kernel: `(signed, float)`.
fn dtype(d: &dyn Dialect, kernel: &KernelFn) -> Result<(bool, bool), LowerError> {
    match kernel.compute {
        ElementKind::I32 => Ok((true, false)),
        ElementKind::U32 => Ok((false, false)),
        ElementKind::I64 if d.wide() => Ok((true, false)),
        ElementKind::U64 if d.wide() => Ok((false, false)),
        ElementKind::F32 if d.float() && !d.double() && !d.half() && !d.bfloat() => {
            Ok((false, true))
        }
        ElementKind::F16 if d.float() && d.half() => Ok((false, true)),
        ElementKind::Bf16 if d.float() && d.bfloat() => Ok((false, true)),
        ElementKind::F64 if d.float() && d.double() => Ok((false, true)),
        other => Err(refuse(
            d.name(),
            kernel,
            if let Some(why) = d.float_refusal().filter(|_| {
                matches!(
                    other,
                    ElementKind::F16 | ElementKind::Bf16 | ElementKind::F32 | ElementKind::F64
                )
            }) {
                format!("a {other:?} kernel is not lowered: {why}")
            } else if matches!(other, ElementKind::I64 | ElementKind::U64) {
                format!(
                    "v1 lowers integer kernels only (I32/U32 here: this dialect has no 64-bit integer spelling); compute dtype is {other:?}"
                )
            } else {
                format!(
                    "v1 lowers integer kernels only (and F32/F64 where the dialect spells it); compute dtype is {other:?}"
                )
            },
        )),
    }
}

/// Whether a buffer or local of type `elem` may appear in the kernel: the compute dtype, and in a
/// float kernel the other float width and the 32-bit integers (the operands and results of a `Cast`).
fn buffer_elem_ok(d: &dyn Dialect, kernel: &KernelFn, elem: ElementKind) -> bool {
    let narrow_int = d.narrow_ints()
        && matches!(kernel.compute, ElementKind::I32 | ElementKind::U32)
        && matches!(
            elem,
            ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
        );
    let other_float = matches!(kernel.compute, ElementKind::F32 | ElementKind::F64)
        && matches!(elem, ElementKind::F32 | ElementKind::F64);
    let fp8 = d.fp8() && kernel.compute == ElementKind::F32 && is_fp8(elem);
    elem == kernel.compute
        || narrow_int
        || fp8
        || (d.float()
            && matches!(
                kernel.compute,
                ElementKind::F32 | ElementKind::F64 | ElementKind::F16
            )
            && (other_float || matches!(elem, ElementKind::I32 | ElementKind::U32)))
}

/// The dialect's reason why an 8- or 16-bit integer `elem` has no spelling, phrased to follow a subject.
fn narrow_reason(d: &dyn Dialect, elem: ElementKind) -> Option<String> {
    if !matches!(
        elem,
        ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
    ) || d.narrow_ints()
    {
        return None;
    }
    d.narrow_refusal()
        .map(|why| format!("is a {elem:?}, an 8- or 16-bit integer: {why}"))
}

/// One buffer parameter, or a decline.
fn buffer(d: &dyn Dialect, kernel: &KernelFn, i: usize, viewed: bool) -> Result<Decl, LowerError> {
    let p = &kernel.params[i];
    match &p.kind {
        ParamKind::Buffer { elem, role, rank }
            if buffer_elem_ok(d, kernel, *elem) && (viewed || rank.is_none_or(|r| r == 1)) =>
        {
            Ok(Decl {
                name: format!("b{i}"),
                binding: u32::try_from(i).expect("binding fits u32"),
                role: *role,
                elem: *elem,
                len: 0,
                private: false,
                atomic: false,
                spec_local: None,
                len_spec: None,
            })
        }
        ParamKind::Scalar { ty, local }
            if *ty == kernel.compute && sizes_array(kernel, *local) && !d.wide() && !d.float() =>
        {
            Ok(Decl {
                name: format!("s{i}"),
                binding: u32::try_from(i).expect("spec id fits u32"),
                role: BufferRole::Read,
                elem: kernel.compute,
                len: 0,
                private: false,
                atomic: false,
                spec_local: Some(*local),
                len_spec: None,
            })
        }
        ParamKind::Scalar { ty, local }
            if *ty == kernel.compute && sizes_array(kernel, *local) && d.wide() =>
        {
            Err(refuse(
                d.name(),
                kernel,
                format!(
                    "a specialization-constant extent (parameter `{}`) is not lowered for a 64-bit kernel",
                    p.name
                ),
            ))
        }
        _ => {
            let narrow = match &p.kind {
                ParamKind::Buffer { elem, .. } => narrow_reason(d, *elem),
                _ => None,
            };
            Err(refuse(
                d.name(),
                kernel,
                narrow.map_or_else(
                    || {
                        format!(
                            "parameter `{}` is not a flat buffer of the compute dtype",
                            p.name
                        )
                    },
                    |why| format!("parameter `{}` {why}", p.name),
                ),
            ))
        }
    }
}

/// Whether some allocation takes its extent from the scalar parameter declaring `local`.
fn sizes_array(kernel: &KernelFn, local: u32) -> bool {
    kernel
        .allocs
        .iter()
        .any(|a| a.extent == Extent::Param(local))
}

/// The identifier of the specialization constant the scalar parameter declaring `local` becomes.
fn spec_name(kernel: &KernelFn, local: u32) -> Option<String> {
    kernel.params.iter().position(|p| {
        matches!(&p.kind, ParamKind::Scalar { ty, local: l } if *l == local && *ty == kernel.compute)
    }).map(|i| format!("s{i}"))
}

/// A shared array whose extent is the scalar parameter declaring `local`, or a decline.
fn dynamic_shared(
    d: &dyn Dialect,
    kernel: &KernelFn,
    i: usize,
    local: u32,
) -> Result<Decl, LowerError> {
    let Some(name) = spec_name(kernel, local) else {
        return Err(refuse(
            d.name(),
            kernel,
            format!(
                "allocation `{}` has a dynamic extent from local {local}, which is no scalar parameter of the compute dtype",
                kernel.allocs[i].name
            ),
        ));
    };
    Ok(Decl {
        name: format!("a{i}"),
        binding: 0,
        role: BufferRole::ReadWrite,
        elem: kernel.compute,
        len: 0,
        private: false,
        atomic: false,
        spec_local: None,
        len_spec: Some(name),
    })
}

/// One shared allocation, or a decline.
fn shared(d: &dyn Dialect, kernel: &KernelFn, i: usize) -> Result<Decl, LowerError> {
    let a = &kernel.allocs[i];
    match (a.space, a.extent) {
        (MemorySpace::Shared | MemorySpace::Private, Extent::Static(n))
            if a.elem == kernel.compute =>
        {
            Ok(Decl {
                name: format!("a{i}"),
                binding: 0,
                role: BufferRole::ReadWrite,
                elem: kernel.compute,
                len: n,
                private: a.space == MemorySpace::Private,
                atomic: false,
                spec_local: None,
                len_spec: None,
            })
        }
        (MemorySpace::Shared, Extent::Param(l)) if a.elem == kernel.compute => {
            dynamic_shared(d, kernel, i, l)
        }
        (MemorySpace::Constant, _) => Err(refuse(
            d.name(),
            kernel,
            format!(
                "allocation `{}` is in the Constant space, which an allocation cannot initialise (ROADMAP 8k: a constant table needs an initialiser the IR does not carry)",
                a.name
            ),
        )),
        (MemorySpace::Tile, _) => Err(refuse(
            d.name(),
            kernel,
            format!(
                "allocation `{}` is in the Tile space (unpopped 0.62), which is declined by name until the tile statements are lowered (ROADMAP row 8j)",
                a.name
            ),
        )),
        _ => Err(refuse(
            d.name(),
            kernel,
            format!(
                "allocation `{}` is not a static shared or private array of the compute dtype (a shared array may have a dynamic extent from a scalar parameter)",
                a.name
            ),
        )),
    }
}

/// Whether `place` is one the walker spells (one coordinate, or a shared element).
pub(crate) fn place_ok(place: &Place) -> bool {
    match place {
        Place::Logical { coords, .. } => coords.len() == 1,
        Place::Alloc { .. } => true,
        _ => false,
    }
}

/// The name the walker gives the buffer or array `place` addresses (`b0`, `a1`).
pub(crate) fn place_name(place: &Place) -> Option<String> {
    match place {
        // A byte-addressed place reaches the same storage, so it is typed as that storage is (atomically, say).
        Place::Logical { buffer, .. } | Place::Raw { buffer, .. } => Some(format!("b{buffer}")),
        Place::Alloc { alloc, .. } | Place::AllocRaw { alloc, .. } => Some(format!("a{alloc}")),
        _ => None,
    }
}

/// The names of the buffers and arrays an atomic statement (at any depth) addresses.
pub(crate) fn atomic_places(block: &unpopped::kernel::Block, into: &mut BTreeSet<String>) {
    for s in &block.0 {
        match s {
            Stmt::AtomicRmw { place, .. }
            | Stmt::AtomicCas { place, .. }
            | Stmt::AtomicCasWeak { place, .. } => {
                into.extend(place_name(place));
            }
            Stmt::If { then, els, .. } => {
                atomic_places(then, into);
                atomic_places(els, into);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => atomic_places(body, into),
            _ => {}
        }
    }
}

/// Whether any statement (at any depth) applies an atomic.
pub(crate) fn uses_atomics(block: &unpopped::kernel::Block) -> bool {
    let mut places = BTreeSet::new();
    atomic_places(block, &mut places);
    !places.is_empty()
}

/// Whether any statement (at any depth) is a subgroup barrier or fence.
pub(crate) fn uses_subgroup(block: &unpopped::kernel::Block) -> bool {
    use unpopped::exec::Scope as S;
    block.0.iter().any(|s| match s {
        Stmt::Barrier { scope, .. } | Stmt::Fence { scope, .. } => *scope == S::Subgroup,
        Stmt::If { then, els, .. } => uses_subgroup(then) || uses_subgroup(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => uses_subgroup(body),
        _ => false,
    })
}

/// The launch shape: present, with a static grid.
fn launch<'k>(
    d: &dyn Dialect,
    kernel: &'k KernelFn,
) -> Result<&'k unpopped::exec::LaunchShape, LowerError> {
    let Some(launch) = kernel.launch.as_ref() else {
        return Err(refuse(
            d.name(),
            kernel,
            "a kernel without a launch shape has no workgroup size",
        ));
    };
    if launch.grid_dims.is_some() {
        return Err(refuse(
            d.name(),
            kernel,
            "a parameter-dependent grid is not lowered",
        ));
    }
    Ok(launch)
}

/// Whether `elem` is a 64-bit local of a 32-bit integer kernel that `d` spells: an element index wider than the data.
fn index64_local(d: &dyn Dialect, kernel: &KernelFn, elem: ElementKind) -> bool {
    d.index64_lit(0, false).is_some()
        && matches!(kernel.compute, ElementKind::I32 | ElementKind::U32)
        && matches!(elem, ElementKind::I64 | ElementKind::U64)
}

/// Whether `elem` is the 32-bit integer of the other signedness than a 32-bit integer kernel's, and `d` spells the
/// type pun that produces one (ROADMAP 8h).
fn other_sign_local(d: &dyn Dialect, kernel: &KernelFn, elem: ElementKind) -> bool {
    use ElementKind::{I32, U32};
    matches!((kernel.compute, elem), (I32, U32) | (U32, I32))
        && d.bitcast("", kernel.compute, elem).is_some()
        // A dialect spells a collective at the kernel's signedness, so a kernel with one holds no other.
        && !crate::stmt::uses_collective(&kernel.body)
}

/// The element type a local of type `elem` is declared as. A `Bool` local is an ordinary integer local of the
/// compute dtype that holds 0 or 1: a condition reads `!= 0`, so it needs no type of its own.
pub(crate) fn spelled(kernel: &KernelFn, elem: ElementKind) -> ElementKind {
    if elem == ElementKind::Bool && matches!(kernel.compute, ElementKind::I32 | ElementKind::U32) {
        kernel.compute
    } else {
        elem
    }
}

/// The type of each local as the walkers see it: a scalar as its spelled type (a `Bool` local as the compute dtype), the declared type for a vector.
pub fn local_tys(kernel: &KernelFn) -> Vec<unpopped::types::Ty> {
    kernel
        .locals
        .iter()
        .map(|l| {
            if l.lanes == 1 {
                unpopped::types::Ty::Scalar(spelled(kernel, l.elem))
            } else {
                l.ty()
            }
        })
        .collect()
}

/// Every local must be a scalar of the compute dtype.
fn locals(d: &dyn Dialect, kernel: &KernelFn, viewed: bool) -> Result<(), LowerError> {
    // A viewed kernel's counters and extents are 32-bit integers of either signedness.
    let index = |e| viewed && matches!(e, ElementKind::I32 | ElementKind::U32);
    let vectors = crate::vector::native(d, kernel);
    match kernel.locals.iter().position(|l| {
        let ok = buffer_elem_ok(d, kernel, spelled(kernel, l.elem))
            || index(l.elem)
            || index64_local(d, kernel, l.elem)
            || (l.lanes == 1 && other_sign_local(d, kernel, l.elem));
        (l.lanes != 1 && !vectors) || !ok
    }) {
        Some(i) => Err(refuse(
            d.name(),
            kernel,
            narrow_reason(d, kernel.locals[i].elem).map_or_else(
                || format!("local {i} is not a scalar of the compute dtype"),
                |why| format!("local {i} {why}"),
            ),
        )),
        None => Ok(()),
    }
}

/// A float kernel using both `F32` and `F64` (a conversion between them, or a buffer of the other
/// width) needs float controls at two widths, which a dialect may be unable to declare.
fn mixed_widths(d: &dyn Dialect, kernel: &KernelFn) -> Result<(), LowerError> {
    if !d.float() || d.mixed_float_widths() {
        return Ok(());
    }
    let elems = kernel
        .params
        .iter()
        .filter_map(|p| match &p.kind {
            ParamKind::Buffer { elem, .. } => Some(*elem),
            _ => None,
        })
        .chain(kernel.locals.iter().map(|l| l.elem))
        .chain([kernel.compute]);
    let has = |t: ElementKind| elems.clone().any(|e| e == t);
    if has(ElementKind::F32) && has(ElementKind::F64) {
        return Err(refuse(
            d.name(),
            kernel,
            "a kernel using both F32 and F64 is not lowered: its float controls would be declared at two widths, which this dialect cannot name",
        ));
    }
    Ok(())
}

/// A subgroup size range must hold a size a Vulkan device can have: a power of two from 1 to 128. The
/// text targets cannot pin the size either (the host does, from the launch's range), so a range no
/// device could satisfy is refused here by name.
fn subgroup_range(
    d: &dyn Dialect,
    kernel: &KernelFn,
    launch: &unpopped::exec::LaunchShape,
) -> Result<(), LowerError> {
    let Some(sg) = launch.subgroup else {
        return Ok(());
    };
    if sg.min >= 1 && (sg.min..=sg.max.min(128)).any(u32::is_power_of_two) {
        return Ok(());
    }
    Err(refuse(
        d.name(),
        kernel,
        format!(
            "the required subgroup size range {}..={} holds no power of two up to 128, so no Vulkan device can run it",
            sg.min, sg.max
        ),
    ))
}

/// Run every check; see the crate docs for the scope.
pub(crate) fn check(d: &dyn Dialect, kernel: &KernelFn) -> Result<Scope, LowerError> {
    check_kernel(kernel).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!("check_kernel refused kernel `{}`: {e:?}", kernel.name),
    })?;
    checked(d, kernel)
}

/// [`check`] for a kernel the IR checker has already accepted (a module's entry, by `check_module`).
pub(crate) fn checked(d: &dyn Dialect, kernel: &KernelFn) -> Result<Scope, LowerError> {
    let (signed, float) = dtype(d, kernel)?;
    let launch = launch(d, kernel)?;
    let viewed = d.view_offset(0, &[]).is_some() && crate::view_interface(kernel).is_some();
    locals(d, kernel, viewed)?;
    subgroup_range(d, kernel, launch)?;
    let mut buffers = (0..kernel.params.len())
        .filter(|&i| {
            !(viewed
                && matches!(
                    kernel.params[i].kind,
                    ParamKind::Scalar { .. } | ParamKind::Struct { .. }
                ))
        })
        .map(|i| buffer(d, kernel, i, viewed))
        .collect::<Result<Vec<_>, _>>()?;
    if viewed {
        for (slot, b) in (0u32..).zip(buffers.iter_mut()) {
            b.binding = slot;
        }
    }
    let mut shared = (0..kernel.allocs.len())
        .map(|i| shared(d, kernel, i))
        .collect::<Result<Vec<_>, _>>()?;
    mixed_widths(d, kernel)?;
    let mut atomic = BTreeSet::new();
    if d.typed_atomics() {
        atomic_places(&kernel.body, &mut atomic);
    }
    for decl in buffers.iter_mut().chain(shared.iter_mut()) {
        decl.atomic = atomic.contains(&decl.name);
    }
    let is_narrow = |e: ElementKind| {
        matches!(
            e,
            ElementKind::I8 | ElementKind::U8 | ElementKind::I16 | ElementKind::U16
        )
    };
    let index64 = kernel
        .locals
        .iter()
        .any(|l| index64_local(d, kernel, l.elem));
    let other_sign = kernel
        .locals
        .iter()
        .any(|l| other_sign_local(d, kernel, l.elem));
    // A wide index mixes widths as a narrow kernel does: typed temporaries and casts. So does a punned local.
    let narrow = index64
        || other_sign
        || buffers.iter().any(|b| is_narrow(b.elem))
        || kernel.locals.iter().any(|l| is_narrow(l.elem))
        // An integer viewed kernel mixes `I32` and `U32` as a narrow one does: typed temporaries and casts.
        || (viewed && !float);
    Ok(Scope {
        signed,
        narrow,
        float,
        viewed,
        index64,
        other_sign,
        block: launch.block,
        grid: launch.grid,
        buffers,
        shared,
        subgroup: uses_subgroup(&kernel.body) || launch.subgroup.is_some(),
        atomic,
        rte: std::cell::RefCell::new(BTreeSet::new()),
        backend: d.name(),
    })
}
