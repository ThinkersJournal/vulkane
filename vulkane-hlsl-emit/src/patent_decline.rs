// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statements this emitter refuses **by name** because lowering them to a hardware operation on non-NVIDIA
//! hardware risks infringing NVIDIA's patents. Fourteen names: the four of board 434 C plus `CollectiveTuple` (CireSnave 2026-11-13) and the
//! seven of its extension (CireSnave 2026-11-16), plus `CopyUnpack` (unpopped 0.58) and `LaunchGrid` (board 539).
//!
//! - Board 434 C, *"emitters may lower AsyncWait/CopyAsync/AsyncCommit/Collective for NVIDIA devices ... and decline by
//!   name for non-NVIDIA devices"* (CireSnave 2026-11-13, "434: C."): `CopyAsync`, `AsyncCommit`, `AsyncWait` (NVIDIA
//!   US11294713B2 and US12118382B2, an API that blocks a thread's instructions around an asynchronous shared-memory
//!   copy; `unpopped` `docs/PATENT-SWEEP.md` hit 22) and `Collective`, and `CollectiveTuple`. `CollectiveTuple` is the tuple form of `Collective`: 434 C read as covering it; not named in the
//!   ruling's list (pm-kernels 2026-11-17, PM no objection; rockfish, bonefish and fishstringer decline the family).
//!
//! CireSnave 2026-11-16, verbatim: *"For that patent, we add a note about the potential for infringement if
//! non-Nvidia-specific emitters lower those operations to hardware ops and we ensure our projects' emitters for
//! other manufacturers' hardware know about that and we consider ourselves not infringing."* and, for the second
//! patent, *"I think we treat that patent like the others that are Nvidia-only. Add a note and specifically notify
//! our non-Nvidia-emitter builders about the potential for infringement and not to."*
//!
//! Board 434 C extended (2026-11-16):
//! - NVIDIA US11803380B2 (a synchronization barrier with an arrival counter, a phase and a hardware copy operator):
//!   `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk` (completes on an mbarrier) and
//!   `Tcgen05Commit` (arrives on an mbarrier).
//! - NVIDIA US12204897B2 and its continuation US12710961B2 (a wait on a count of pending matrix-multiply
//!   operations): `WgmmaWait`.
//!
//!
//! Board 539 (CireSnave 2026-12-02; `unpopped` `docs/PATENT-SWEEP.md`): `LaunchGrid` (a running kernel starts a new
//! grid). `unpopped` 0.67 says emitters for targets other than NVIDIA CUDA must decline it by name, because
//! implementing it there would likely violate US 12,650,881 or US 12,801,436 (findings, not a clearance, not legal
//! advice). **Do not lower it in this crate.**
//!
//! [`KernelFn::max_depth`] (bounded recursion, `unpopped` 0.67) is refused by name too; that is not a patent refusal:
//! only a CUDA target spells it.
//!
//! **Do not lower any of these to a hardware operation in this crate.** The walk below matches every [`Stmt`]
//! variant explicitly and has no wildcard arm, so a new statement fails to compile here until someone decides which
//! side of this list it is on.

use unpopped::backend::LowerError;
use unpopped::kernel::{Block, CollectiveKind, KernelFn, Stmt};
use vulkane_kernel_text::collective_is_ruled;

/// The reason text the four board 434 C refusals carry, so a caller and a test can recognise it.
pub(crate) const DECLINED_434C: &str = "declined: possible exposure, board 434 C";
/// The reason text the seven board 434 C extended refusals carry.
pub(crate) const DECLINED_434C_EXT: &str = "declined: possible exposure, board 434 C extended";
/// The reason text the board 539 refusal (`LaunchGrid`) carries.
pub(crate) const DECLINED_539: &str = "declined: possible exposure, board 539";
/// The refusal text of a kernel that declares [`KernelFn::max_depth`].
pub(crate) const DECLINED_MAX_DEPTH: &str =
    "bounded recursion (`KernelFn::max_depth`) is declined by name; only a CUDA target spells it";

/// The name of the first declined statement in `block` and the ruling text it carries, looking inside `If`, `For`
/// and `While` at any depth.
fn find(block: &Block) -> Option<Declined> {
    block.0.iter().find_map(find_stmt)
}

/// A declined statement's name and the ruling text its refusal carries.
type Declined = (&'static str, &'static str);

fn find_stmt(stmt: &Stmt) -> Option<Declined> {
    if is_lifted(stmt) {
        return None;
    }
    declined_434c(stmt)
        .or_else(|| declined_extension(stmt))
        .or_else(|| declined_539(stmt))
        .or_else(|| nested(stmt))
}

/// A `Collective` this emitter lowers (board 506 A, narrowed): the ruled set of [`collective_is_ruled`] **without** `Vote`
/// (the vote hold: nothing new for votes). Every other collective stays declined by name.
fn is_lifted(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Collective { kind, scope, .. }
        if collective_is_ruled(kind, *scope) && !matches!(kind, CollectiveKind::Vote(_)))
}

fn block_has_lifted(block: &Block) -> bool {
    block.0.iter().any(|s| {
        is_lifted(s)
            || match s {
                Stmt::If { then, els, .. } => block_has_lifted(then) || block_has_lifted(els),
                Stmt::For { body, .. } | Stmt::While { body, .. } => block_has_lifted(body),
                _ => false,
            }
    })
}

/// Whether the kernel holds a collective this emitter lowers, at any depth.
pub(crate) fn has_lifted_collective(kernel: &KernelFn) -> bool {
    block_has_lifted(&kernel.body)
}

/// The five of board 434 C. The wildcard is fine here: exhaustiveness is enforced by [`nested`].
fn declined_434c(stmt: &Stmt) -> Option<Declined> {
    let name = match stmt {
        Stmt::CopyAsync { .. } => "CopyAsync",
        Stmt::AsyncCommit => "AsyncCommit",
        Stmt::AsyncWait { .. } => "AsyncWait",
        Stmt::Collective { .. } => "Collective",
        Stmt::CollectiveTuple { .. } => "CollectiveTuple",
        _ => return None,
    };
    Some((name, DECLINED_434C))
}

/// The seven of the 2026-11-16 extension, and `CopyUnpack` (unpopped 0.58: its own doc says the `CopyBulk` patent note applies and
/// emitters for other manufacturers decline it).
fn declined_extension(stmt: &Stmt) -> Option<Declined> {
    let name = match stmt {
        Stmt::MbarInit { .. } => "MbarInit",
        Stmt::MbarArrive { .. } => "MbarArrive",
        Stmt::MbarCompleteTx { .. } => "MbarCompleteTx",
        Stmt::MbarWait { .. } => "MbarWait",
        Stmt::CopyBulk { .. } => "CopyBulk",
        Stmt::Tcgen05Commit { .. } => "Tcgen05Commit",
        Stmt::WgmmaWait { .. } => "WgmmaWait",
        Stmt::CopyUnpack { .. } => "CopyUnpack",
        _ => return None,
    };
    Some((name, DECLINED_434C_EXT))
}

/// `LaunchGrid`, board 539.
fn declined_539(stmt: &Stmt) -> Option<Declined> {
    matches!(stmt, Stmt::LaunchGrid { .. }).then_some(("LaunchGrid", DECLINED_539))
}

/// Look inside `If`, `For` and `While`. **This match has no wildcard arm on purpose**: it names every [`Stmt`] variant,
/// so a new statement in `unpopped` fails to compile here until someone decides which side of the declined list it is
/// on. The declined ones are listed (and answered `None`: they were already found by the two functions above).
fn nested(stmt: &Stmt) -> Option<Declined> {
    match stmt {
        Stmt::If { then, els, .. } => find(then).or_else(|| find(els)),
        Stmt::For { body, .. } | Stmt::While { body, .. } => find(body),
        // The declined statements (found above, and none holds a block).
        Stmt::CopyAsync { .. }
        | Stmt::AsyncCommit
        | Stmt::AsyncWait { .. }
        | Stmt::Collective { .. }
        | Stmt::CollectiveTuple { .. }
        | Stmt::MbarInit { .. }
        | Stmt::MbarArrive { .. }
        | Stmt::MbarCompleteTx { .. }
        | Stmt::MbarWait { .. }
        | Stmt::CopyBulk { .. }
        | Stmt::Tcgen05Commit { .. }
        | Stmt::WgmmaWait { .. }
        | Stmt::CopyUnpack { .. }
        | Stmt::LaunchGrid { .. }
        // Every other statement is not declined by name here; the kernel layer is not lowered by this emitter at all
        // yet, so the default refusal applies.
        | Stmt::Let { .. }
        | Stmt::Load { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::MaskedLoad { .. }
        | Stmt::MaskedStore { .. }
        | Stmt::SetPtr { .. }
        | Stmt::LetGroup { .. }
        | Stmt::AssignGroup { .. }
        | Stmt::StoreAggregate { .. }
        | Stmt::LoadGroup { .. }
        | Stmt::Trap
        | Stmt::Print { .. }
        | Stmt::Sleep { .. }
        | Stmt::Sample { .. }
        | Stmt::MatVec { .. }
        | Stmt::OuterAccumulate { .. }
        | Stmt::Break
        | Stmt::Continue
        | Stmt::Return
        | Stmt::Barrier { .. }
        | Stmt::AtomicRmw { .. }
        | Stmt::AtomicCas { .. }
        | Stmt::MulticastLoadReduce { .. }
        | Stmt::GridDepWait
        | Stmt::GridDepLaunchDependents
        | Stmt::ProxyFence { .. }
        | Stmt::Fence { .. }
        | Stmt::Assume { .. }
        | Stmt::ScheduleHint { .. }
        | Stmt::Mma { .. }
        | Stmt::TileLoad { .. }
        | Stmt::TileMma { .. }
        | Stmt::TileFill { .. }
        | Stmt::TileConvert { .. }
        | Stmt::TileStore { .. }
        | Stmt::MatrixLoad { .. }
        | Stmt::MatrixStore { .. }
        | Stmt::Wgmma { .. }
        | Stmt::WgmmaCommit
        | Stmt::WgmmaFence
        | Stmt::Tcgen05Mma { .. }
        | Stmt::Tcgen05Ld { .. }
        | Stmt::Tcgen05Alloc { .. }
        | Stmt::Tcgen05Dealloc { .. }
        | Stmt::Tcgen05RelinquishPermit
        | Stmt::Call { .. }
        | Stmt::CallTuple { .. }
        | Stmt::ExternCall { .. }
        | Stmt::MarkedLoad { .. }
        | Stmt::MarkedStore { .. }
        | Stmt::AtomicLoad { .. }
        | Stmt::AtomicStore { .. }
        | Stmt::ReadCounter { .. }
        | Stmt::RegisterBudget { .. }
        | Stmt::StreamKShare { .. }
        | Stmt::WorkRequest { .. }
        | Stmt::GridRegisters { .. }
        | Stmt::MaskedSync { .. }
        | Stmt::MaskedCollective { .. }
        | Stmt::MbarExpectTx { .. }
        | Stmt::MbarTestWait { .. }
        | Stmt::MbarInitFence
        | Stmt::MbarCluster { .. }
        | Stmt::BindlessLoad { .. }
        | Stmt::BindlessStore { .. }
        | Stmt::Tcgen05MmaPair { .. }
        | Stmt::Tcgen05Cp { .. }
        | Stmt::MmaRawDescriptor { .. }
        | Stmt::Tcgen05Shift { .. }
        | Stmt::Tcgen05CommitMulticast { .. }
        | Stmt::CopyBulkMulticast { .. }
        | Stmt::CopyTensor { .. }
        | Stmt::PrefetchTensor { .. }
        | Stmt::CopyTensorStore { .. }
        | Stmt::GatherTensor { .. }
        | Stmt::ScatterTensor { .. }
        | Stmt::TensorMapReplace { .. }
        | Stmt::TensorMapFence { .. }
        | Stmt::TensorMapCopyFence { .. }
        | Stmt::CopyBulkStore { .. }
        | Stmt::CopyBulkReduce { .. }
        | Stmt::CopyBulkCluster { .. }
        | Stmt::StoreAsyncCluster { .. }
        | Stmt::AsyncCopyArrive { .. }
        | Stmt::BulkCommit
        | Stmt::BulkWait { .. } => None,
    }
}

/// Whether the kernel holds a statement refused by name.
pub(crate) fn is_declined(kernel: &KernelFn) -> bool {
    find(&kernel.body).is_some() || kernel.max_depth.is_some()
}

/// `Backend::lower_kernel` for an emitter that does not lower kernel-layer kernels yet: the typed refusal
/// [`LowerError::UnsupportedKernel`], and when the kernel holds a declined statement the refusal NAMES it.
pub(crate) fn refuse_kernel(backend: &str, kernel: &KernelFn) -> LowerError {
    let detail = match find(&kernel.body) {
        Some((name, ruling)) => format!(
            "backend `{backend}` refuses `Stmt::{name}` by name ({ruling}); it is not lowered to a hardware operation on non-NVIDIA hardware (kernel `{}`)",
            kernel.name
        ),
        None if kernel.max_depth.is_some() => format!(
            "backend `{backend}`: {DECLINED_MAX_DEPTH} (kernel `{}`)",
            kernel.name
        ),
        None => format!(
            "backend `{backend}` does not lower kernel-layer kernels (kernel `{}`)",
            kernel.name
        ),
    };
    LowerError::UnsupportedKernel { detail }
}
