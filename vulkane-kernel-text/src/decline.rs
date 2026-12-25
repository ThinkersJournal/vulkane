// SPDX-License-Identifier: MIT OR Apache-2.0
//! Statements this emitter refuses **by name**: it does not lower them to a hardware operation on non-NVIDIA
//! hardware. Fourteen names.
//!
//! - Board 434 C (CireSnave 2026-11-13): `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple`
//!   (the tuple form of `Collective`; pm-kernels 2026-11-17).
//! - Board 434 C extended (2026-11-16): `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`,
//!   `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (unpopped 0.58).
//! - Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Only a CUDA target lowers it.
//!
//! [`KernelFn::max_depth`] (bounded recursion, `unpopped` 0.67) is refused by name too; for a different reason:
//! only a CUDA target spells it.
//!
//! **Do not lower any of these to a hardware operation in this crate.** The walk below matches every [`Stmt`]
//! variant explicitly and has no wildcard arm, so a new statement fails to compile here until someone decides which
//! side of this list it is on.

use unpopped::backend::LowerError;
use unpopped::exec::Scope;
use unpopped::ir::ReduceOp;
use unpopped::kernel::{Block, CollectiveKind, KernelFn, Stmt};

/// The reason text the four board 434 C refusals carry, so a caller and a test can recognise it.
pub const DECLINED_434C: &str = "declined by name, board 434 C";
/// The reason text the seven board 434 C extended refusals carry.
pub const DECLINED_434C_EXT: &str = "declined by name, board 434 C extended";
/// The reason text the board 539 refusal (`LaunchGrid`) carries.
pub const DECLINED_539: &str = "declined by name, board 539";
/// The refusal text of a kernel that declares [`KernelFn::max_depth`].
pub const DECLINED_MAX_DEPTH: &str =
    "bounded recursion (`KernelFn::max_depth`) is declined by name; only a CUDA target spells it";

/// The name of the first declined statement in `block` and the ruling text it carries, looking inside `If`, `For`
/// and `While` at any depth.
fn find(block: &Block, lift: bool) -> Option<Declined> {
    block.0.iter().find_map(|s| find_stmt(s, lift))
}

/// A declined statement's name and the ruling text its refusal carries.
type Declined = (&'static str, &'static str);

fn find_stmt(stmt: &Stmt, lift: bool) -> Option<Declined> {
    declined_434c(stmt, lift)
        .or_else(|| declined_extension(stmt))
        .or_else(|| declined_539(stmt))
        .or_else(|| nested(stmt, lift))
}

/// The five of board 434 C. The wildcard is fine here: exhaustiveness is enforced by [`nested`].
fn declined_434c(stmt: &Stmt, lift: bool) -> Option<Declined> {
    // Board 506 "A" (narrowed): a dialect that lowers subgroup collectives leaves the RULED kinds alone; every other `Collective`
    // (a scan, a user combine, a block scope) keeps the 434 C marker, and so does every `CollectiveTuple`.
    if let Stmt::Collective { kind, scope, .. } = stmt {
        if lift && collective_is_ruled(kind, *scope) {
            return None;
        }
    }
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

/// The seven of the 2026-11-16 extension, and `CopyUnpack` (unpopped 0.58: its own doc says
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
fn nested(stmt: &Stmt, lift: bool) -> Option<Declined> {
    match stmt {
        Stmt::If { then, els, .. } => find(then, lift).or_else(|| find(els, lift)),
        Stmt::For { body, .. } | Stmt::While { body, .. } => find(body, lift),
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
        // Every other statement is not declined by name here.
        | Stmt::Let { .. }
        | Stmt::Load { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::MaskedLoad { .. }
        | Stmt::MaskedStore { .. }
        | Stmt::SetPtr { .. }
        | Stmt::StorePtr { .. }
        | Stmt::PtrToInt { .. }
        | Stmt::LetGroup { .. }
        | Stmt::AssignGroup { .. }
        | Stmt::StoreAggregate { .. }
        | Stmt::LoadGroup { .. }
        | Stmt::Trap
        | Stmt::ImageQuery { .. }
        | Stmt::SurfaceStore { .. }
        | Stmt::MarkedMaskedLoad { .. }
        | Stmt::AtomicRmwL2 { .. }
        | Stmt::LaneFact { .. }
        | Stmt::ReleaseAsyncGlobal { .. }
        | Stmt::CopyTensorMulticast { .. }
        | Stmt::Print { .. }
        | Stmt::PtrCompare { .. }
        | Stmt::LoadLanes { .. }
        | Stmt::StoreLanes { .. }
        | Stmt::AtomicCasWeak { .. }
        | Stmt::LaneShuffle { .. }
        | Stmt::ClusterProxyFence { .. }
        | Stmt::MbarInval { .. }
        | Stmt::MbarArriveDrop { .. }
        | Stmt::PrefetchBulk { .. }
        | Stmt::Tcgen05Fence { .. }
        | Stmt::Tcgen05St { .. }
        | Stmt::Tcgen05WaitLd
        | Stmt::Tcgen05WaitSt
        | Stmt::TileAxpby { .. }
        | Stmt::TileShape { .. }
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

/// Whether a `Collective` of `kind` over `scope` is in the set CireSnave ruled liftable on non-NVIDIA targets (board 506 "A", narrowed,
/// 2026-11-26): subgroup-scope **reductions** (sum, product, max, min, and, or, xor), **shuffles**, **votes** and **broadcasts**.
/// Everything else stays declined by name with the 434 C marker: scans (inclusive or exclusive, any op), user combines
/// (`ReduceWith`, `ScanWith`), `CollectiveTuple`, and every `Block`-scope collective.
#[must_use]
pub fn collective_is_ruled(kind: &CollectiveKind, scope: Scope) -> bool {
    if scope != Scope::Subgroup {
        return false;
    }
    match kind {
        CollectiveKind::Reduce(op) => matches!(
            op,
            ReduceOp::Sum
                | ReduceOp::Prod
                | ReduceOp::Max
                | ReduceOp::Min
                | ReduceOp::And
                | ReduceOp::Or
                | ReduceOp::Xor
        ),
        CollectiveKind::Shuffle { .. }
        | CollectiveKind::Vote(_)
        | CollectiveKind::Broadcast { .. } => true,
        _ => false,
    }
}

/// The by-name refusal of the first declined statement in `kernel` (at any depth), or `None`.
///
/// `backend` is the name used in the text (`glsl`, `wgsl`). Every `Collective` is declined; see [`declined_by_name_with`] for a
/// target that lowers the ruled subgroup collectives.
#[must_use]
pub fn declined_by_name(backend: &str, kernel: &KernelFn) -> Option<LowerError> {
    declined_by_name_with(false, backend, kernel)
}

/// As [`declined_by_name`], for a target that **lowers the ruled subgroup collectives** (`lift_subgroup`: see
/// [`collective_is_ruled`]); the other collectives, and every other declined statement, are still refused by name.
#[must_use]
pub fn declined_by_name_with(
    lift_subgroup: bool,
    backend: &str,
    kernel: &KernelFn,
) -> Option<LowerError> {
    let Some((name, ruling)) = find(&kernel.body, lift_subgroup) else {
        return kernel.max_depth.map(|_| LowerError::UnsupportedKernel {
            detail: format!(
                "backend `{backend}`: {DECLINED_MAX_DEPTH} (kernel `{}`)",
                kernel.name
            ),
        });
    };
    Some(LowerError::UnsupportedKernel {
        detail: format!(
            "backend `{backend}` refuses `Stmt::{name}` by name ({ruling}); it is not lowered to a hardware operation on non-NVIDIA hardware (kernel `{}`)",
            kernel.name
        ),
    })
}
