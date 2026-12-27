// SPDX-License-Identifier: MIT OR Apache-2.0
//! Where every [`Stmt`] variant stands in this repository's emitters (ROADMAP row 9f).

use unpopped::kernel::Stmt;

use crate::decline::collective_is_ruled;

/// What the emitters of this repository do with a statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Lowered by the shared walker and by the SPIR-V emitter (`Assume` by omission: it emits nothing).
    Lowered,
    /// Not lowered yet, and a ROADMAP row says what it waits for (the text).
    Row(&'static str),
    /// Refused by name (board 434 C, its extension, and board 539): see `declined_by_name`.
    Patent,
    /// An NVIDIA-specific operation with no spelling in the target languages of this repository; the reason.
    Nvidia(&'static str),
}

/// The coverage of `stmt` for an emitter that lowers the ruled subgroup collectives (`lift_subgroup`, the answer of
/// `Dialect::subgroup_collectives()`: WGSL and MSL since #186) or not (every other emitter). It is [`coverage`] except for a
/// `Stmt::Collective` that [`collective_is_ruled`] admits, which a lifting emitter LOWERS: [`coverage`] alone says "refused by
/// name" (ROADMAP row 8w). It calls `collective_is_ruled` exactly, so what counts as lowered cannot widen here without
/// widening there; the unruled kinds and scopes, and `CollectiveTuple`, stay [`Coverage::Patent`] for every emitter.
///
/// `Lowered` here answers whether it is refused by name, not "does every emitter lower every form": MSL still
/// declines `Vote(Ballot)` as an unmeasured conversion, a different refusal that its own test pins.
#[must_use]
pub fn coverage_in(lift_subgroup: bool, stmt: &Stmt) -> Coverage {
    if lift_subgroup {
        if let Stmt::Collective { kind, scope, .. } = stmt {
            if collective_is_ruled(kind, *scope) {
                return Coverage::Lowered;
            }
        }
    }
    coverage(stmt)
}

/// The coverage of `stmt`, **dialect-agnostic**: an emitter that lowers the ruled subgroup collectives (WGSL, MSL) lowers more
/// than this says for a `Collective`, so ask [`coverage_in`] with its `subgroup_collectives()`. **This match has no wildcard arm on
/// purpose**: it names every [`Stmt`] variant, so a new
/// statement in `unpopped` fails to compile here until someone decides which of the four it is.
#[must_use]
pub fn coverage(stmt: &Stmt) -> Coverage {
    match stmt {
        Stmt::Let { .. }
        | Stmt::Load { .. }
        | Stmt::Assign { .. }
        | Stmt::Store { .. }
        | Stmt::MaskedLoad { .. }
        | Stmt::MaskedStore { .. }
        | Stmt::If { .. }
        | Stmt::For { .. }
        | Stmt::While { .. }
        | Stmt::Break
        | Stmt::Continue
        | Stmt::Return
        | Stmt::Barrier { .. }
        | Stmt::Fence { .. }
        | Stmt::AtomicRmw { .. }
        | Stmt::AtomicCas { .. }
        // One assignment per result lane, from the source the constant lane list names.
        | Stmt::LaneShuffle { .. }
        // Lowered BY OMISSION (unpopped 0.64, U50): a value fact that reads and writes nothing; no emitted text.
        | Stmt::Assume { .. }
        // Lowered BY OMISSION (unpopped 0.66, U55): a scheduling hint means nothing and ignoring it is always correct.
        | Stmt::ScheduleHint { .. }
        // Rewritten to `Let`, `Assign` and `Store` before the walk (`resolve_aggregates`, unpopped U52).
        | Stmt::LetGroup { .. }
        | Stmt::AssignGroup { .. }
        | Stmt::StoreAggregate { .. }
        | Stmt::LoadGroup { .. }
        // Rewritten to one scalar access per lane before the walk (`resolve_aggregates`).
        | Stmt::LoadLanes { .. }
        | Stmt::StoreLanes { .. }
        // Lowered BY OMISSION (unpopped U48(b)): a pause orders nothing and promises no duration.
        | Stmt::Sleep { .. }
        // Rewritten to a scalar loop before the walk, in a viewed `F32` kernel whose places share one index type.
        | Stmt::MatVec { .. } => Coverage::Lowered,
        // `Print` in SPIR-V, GLSL and HLSL; WGSL and MSL decline it.
        Stmt::Print { .. } => Coverage::Lowered,
        // One atomic call per target; a dialect with no spelling, or an order it cannot spell, declines by name.
        Stmt::AtomicCasWeak { .. } => Coverage::Lowered,
        // Statements unpopped 0.157 added; none is lowered by any emitter here, and each declines by name.
        Stmt::ImageQuery { .. }
        | Stmt::SurfaceStore { .. }
        | Stmt::MarkedMaskedLoad { .. }
        | Stmt::AtomicRmwL2 { .. }
        | Stmt::LaneFact { .. }
        | Stmt::ReleaseAsyncGlobal { .. }
        | Stmt::CopyTensorMulticast { .. } => Coverage::Row(
            "unpopped 0.157-0.166 statements (`ImageQuery`, `SurfaceStore`, `MarkedMaskedLoad`, `AtomicRmwL2`, `LaneFact`, `ReleaseAsyncGlobal`, `CopyTensorMulticast`) are not lowered",
        ),
        Stmt::Trap => Coverage::Row("ROADMAP row 9h: the device effect `Trap` (unpopped U48) is not lowered"),
        // `Sample` of a rank-1 buffer in SPIR-V and GLSL; the other backends and rank 2 decline it.
        Stmt::Sample { .. } => Coverage::Lowered,
        Stmt::OuterAccumulate { .. } => {
            Coverage::Row("ROADMAP row 9h: `OuterAccumulate` is not lowered")
        }
        // Rewritten to branches on the handle before the walk.
        Stmt::BindlessLoad { .. } | Stmt::BindlessStore { .. } => Coverage::Lowered,
        Stmt::SetPtr { .. } | Stmt::StorePtr { .. } | Stmt::PtrToInt { .. } | Stmt::PtrCompare { .. } => Coverage::Row(
            "pointer locals (unpopped U9c and U104: `SetPtr`, `StorePtr`, `PtrToInt`, `PtrCompare`) are not lowered; host-built pointer arrays are not delivered",
        ),
        Stmt::Call { .. } | Stmt::CallTuple { .. } => {
            Coverage::Row("ROADMAP row 8g: device function calls are lowered by `lower_module` only")
        }
        Stmt::ExternCall { .. } => Coverage::Row(
            "ROADMAP row 8g: declined (see `declined_extern`); no target of this repository has its inline asm or linked symbol",
        ),
        Stmt::Mma { .. } | Stmt::MatrixLoad { .. } | Stmt::MatrixStore { .. } => Coverage::Row(
            "ROADMAP row 8j: matrix multiply-accumulate waits on a device with the extension (SPIR-V, GLSL) and on Unpopped's tile statements (Metal)",
        ),
        Stmt::TileLoad { .. }
        | Stmt::TileMma { .. }
        | Stmt::TileFill { .. }
        | Stmt::TileConvert { .. }
        | Stmt::TileStore { .. }
        | Stmt::TileAxpby { .. }
        | Stmt::TileShape { .. } => Coverage::Row(
            "ROADMAP row 8j: the tile statements (unpopped 0.62) are declined by name until a device with the cooperative-matrix extension (SPIR-V, GLSL) or simdgroup matrices (Metal) can run them; no saturating variant and no transpose option",
        ),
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
        | Stmt::LaunchGrid { .. } => Coverage::Patent,
        Stmt::Wgmma { .. } | Stmt::WgmmaCommit | Stmt::WgmmaFence => Coverage::Nvidia(
            "a warpgroup-level asynchronous matrix multiply-accumulate (PTX `wgmma`, Hopper); none of SPIR-V, GLSL, HLSL, WGSL or MSL has a construct with its asynchronous warpgroup semantics",
        ),
        Stmt::Tcgen05Mma { .. }
        | Stmt::Tcgen05Ld { .. }
        | Stmt::Tcgen05Alloc { .. }
        | Stmt::Tcgen05Dealloc { .. }
        | Stmt::Tcgen05RelinquishPermit
        | Stmt::Tcgen05MmaPair { .. }
        | Stmt::Tcgen05Cp { .. }
        | Stmt::Tcgen05Shift { .. }
        | Stmt::Tcgen05CommitMulticast { .. }
        | Stmt::Tcgen05Fence { .. }
        | Stmt::Tcgen05St { .. }
        | Stmt::Tcgen05WaitLd
        | Stmt::Tcgen05WaitSt
        | Stmt::MmaRawDescriptor { .. } => Coverage::Nvidia(
            "a fifth-generation tensor-core operation on tensor memory (PTX `tcgen05`, Blackwell); no target language of this repository has tensor memory",
        ),
        Stmt::ProxyFence { .. } | Stmt::ClusterProxyFence { .. } => Coverage::Nvidia(
            "an async-proxy fence (PTX `fence.proxy.async`, as unpopped documents `ProxyFence`): it orders generic-proxy writes against the asynchronous proxy that `CopyBulk` and `wgmma` use; no target language of this repository has memory proxies",
        ),
        Stmt::GridDepWait | Stmt::GridDepLaunchDependents => Coverage::Nvidia(
            "CUDA programmatic dependent launch (a kernel waiting on, or releasing, the next kernel of a stream); a Vulkan dispatch has no in-kernel dependency on another dispatch",
        ),
        Stmt::MarkedLoad { .. }
        | Stmt::MarkedStore { .. }
        | Stmt::AtomicLoad { .. }
        | Stmt::AtomicStore { .. }
        | Stmt::ReadCounter { .. } => Coverage::Nvidia(
            "`unpopped` documents it as lowered by NVIDIA emitters only",
        ),
        Stmt::RegisterBudget { .. }
        | Stmt::GridRegisters { .. }
        | Stmt::StreamKShare { .. }
        | Stmt::WorkRequest { .. } => Coverage::Nvidia(
            "a CUDA launch, register or work-division operation; a Vulkan dispatch has no spelling for it",
        ),
        Stmt::MaskedSync { .. } | Stmt::MaskedCollective { .. } => Coverage::Nvidia(
            "a subgroup operation over a member mask the thread names (PTX `membermask`)",
        ),
        Stmt::MbarExpectTx { .. }
        | Stmt::MbarTestWait { .. }
        | Stmt::MbarInitFence
        | Stmt::MbarCluster { .. }
        | Stmt::MbarInval { .. }
        | Stmt::MbarArriveDrop { .. }
        | Stmt::AsyncCopyArrive { .. } => Coverage::Nvidia(
            "an `mbarrier` operation; no target language of this repository has that object",
        ),
        Stmt::CopyBulkMulticast { .. }
        | Stmt::PrefetchBulk { .. }
        | Stmt::CopyBulkStore { .. }
        | Stmt::CopyBulkReduce { .. }
        | Stmt::CopyBulkCluster { .. }
        | Stmt::StoreAsyncCluster { .. }
        | Stmt::BulkCommit
        | Stmt::BulkWait { .. } => Coverage::Nvidia(
            "an asynchronous bulk copy or cluster store (PTX `cp.async.bulk`, `st.async`); no target language of this repository has it",
        ),
        Stmt::CopyTensor { .. }
        | Stmt::PrefetchTensor { .. }
        | Stmt::CopyTensorStore { .. }
        | Stmt::GatherTensor { .. }
        | Stmt::ScatterTensor { .. }
        | Stmt::TensorMapReplace { .. }
        | Stmt::TensorMapFence { .. }
        | Stmt::TensorMapCopyFence { .. } => Coverage::Nvidia(
            "a tensor-map operation; no target language of this repository has tensor maps",
        ),
        Stmt::MulticastLoadReduce { .. } => Coverage::Nvidia(
            "an NVLink multicast load-reduce (PTX `multimem`) over several devices' memory; no target language of this repository addresses another device's memory",
        ),
    }
}

/// The sentence an emitter adds to its "not lowered" refusal of `stmt`: the row it waits for, the by-name ruling or
/// the NVIDIA-specific reason, or `None` for a statement the emitters lower (a refusal of one is about its operands).
#[must_use]
pub fn not_lowered_note(stmt: &Stmt) -> Option<String> {
    match coverage(stmt) {
        Coverage::Lowered => None,
        Coverage::Row(why) => Some(why.to_string()),
        Coverage::Patent if matches!(stmt, Stmt::LaunchGrid { .. }) => {
            Some("refused by name (board 539), see `declined_by_name`".to_string())
        }
        Coverage::Patent => {
            Some("refused by name (board 434 C), see `declined_by_name`".to_string())
        }
        Coverage::Nvidia(why) => Some(format!("NVIDIA-specific: {why}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unpopped::exec::Scope;
    use unpopped::kernel::{BarrierKind, Stmt};

    #[test]
    fn the_cheap_to_build_variants_are_classified_as_documented() {
        assert_eq!(coverage(&Stmt::Break), Coverage::Lowered);
        assert_eq!(
            coverage(&Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full
            }),
            Coverage::Lowered
        );
        assert_eq!(coverage(&Stmt::AsyncCommit), Coverage::Patent);
        for s in [
            Stmt::WgmmaCommit,
            Stmt::GridDepWait,
            Stmt::GridDepLaunchDependents,
            Stmt::MbarInitFence,
            Stmt::BulkCommit,
        ] {
            assert!(
                matches!(coverage(&s), Coverage::Nvidia(why) if !why.is_empty()),
                "{s:?}"
            );
        }
    }

    #[test]
    fn the_tile_statements_wait_on_row_8j_and_say_their_limits() {
        use unpopped::ir::ScalarExpr;
        let fill = Stmt::TileFill {
            d: 0,
            value: ScalarExpr::ConstInt(1, unpopped_vocab::ElementKind::U32),
        };
        assert!(
            matches!(coverage(&fill), Coverage::Row(why) if why.contains("row 8j")),
            "{fill:?}"
        );
        let n = not_lowered_note(&fill).expect("a note");
        assert!(
            n.contains("no saturating variant") && n.contains("no transpose option"),
            "{n}"
        );
    }

    #[test]
    fn the_device_effects_are_not_lowered_and_say_so() {
        let n = not_lowered_note(&Stmt::Trap).expect("a note");
        assert!(n.contains("`Trap`") && n.contains("not lowered"), "{n}");
    }

    #[test]
    fn a_pointer_local_statement_is_declined_by_name_with_its_reason() {
        use unpopped::kernel::{PtrBase, PtrExpr};
        let set = Stmt::SetPtr {
            local: 0,
            value: PtrExpr::Base {
                base: PtrBase::Buffer(0),
                index: unpopped::ir::ScalarExpr::ConstInt(0, unpopped_vocab::ElementKind::U32),
            },
        };
        assert!(
            matches!(coverage(&set), Coverage::Row(why) if why.contains("SetPtr")),
            "{set:?}"
        );
        for s in [
            Stmt::StorePtr {
                array: 0,
                index: unpopped::ir::ScalarExpr::ConstInt(0, unpopped_vocab::ElementKind::U32),
                from: 0,
            },
            Stmt::PtrToInt { local: 1, from: 0 },
        ] {
            assert!(
                matches!(coverage(&s), Coverage::Row(why) if why.contains("StorePtr") && why.contains("PtrToInt")),
                "{s:?}"
            );
        }
        let n = not_lowered_note(&set).expect("a note");
        assert!(
            n.contains("pointer locals") && n.contains("not lowered"),
            "{n}"
        );
    }

    #[test]
    fn a_lowered_statement_has_no_note_and_the_others_say_why() {
        assert_eq!(not_lowered_note(&Stmt::Return), None);
        let n = not_lowered_note(&Stmt::GridDepWait).expect("a note");
        assert!(
            n.contains("NVIDIA-specific") && n.contains("dependent launch"),
            "{n}"
        );
        let p = not_lowered_note(&Stmt::AsyncCommit).expect("a note");
        assert!(p.contains("board 434 C"), "{p}");
    }
}

#[cfg(test)]
mod collective_coverage_tests {
    use super::*;
    use unpopped::exec::Scope;
    use unpopped::ir::{ReduceOp, ScalarExpr};
    use unpopped::kernel::{CollectiveKind, ShuffleMode, VoteKind};

    /// Every `CollectiveKind` shape the type has, over every operand an enum carries, so a `(kind, scope)` pair that
    /// `collective_is_ruled` could admit or refuse is in the table.
    fn every_kind() -> Vec<CollectiveKind> {
        let ops = [
            ReduceOp::Sum,
            ReduceOp::Mean,
            ReduceOp::Max,
            ReduceOp::Min,
            ReduceOp::Prod,
            ReduceOp::And,
            ReduceOp::Or,
            ReduceOp::Xor,
        ];
        let mut kinds = Vec::new();
        for mode in [
            ShuffleMode::Idx,
            ShuffleMode::Up,
            ShuffleMode::Down,
            ShuffleMode::Xor,
        ] {
            kinds.push(CollectiveKind::Shuffle {
                mode,
                operand: ScalarExpr::ConstInt(1, unpopped_vocab::ElementKind::U32),
            });
        }
        for v in [VoteKind::All, VoteKind::Any, VoteKind::Ballot] {
            kinds.push(CollectiveKind::Vote(v));
        }
        kinds.push(CollectiveKind::MatchAny);
        for op in ops {
            kinds.push(CollectiveKind::Reduce(op));
            for exclusive in [false, true] {
                kinds.push(CollectiveKind::Scan { op, exclusive });
            }
        }
        kinds.push(CollectiveKind::Broadcast {
            lane: ScalarExpr::ConstInt(3, unpopped_vocab::ElementKind::U32),
        });
        kinds.push(CollectiveKind::ReduceWith { combine: 0 });
        kinds.push(CollectiveKind::ScanWith { combine: 0 });
        kinds
    }

    const SCOPES: [Scope; 7] = [
        Scope::Thread,
        Scope::Subgroup,
        Scope::Warpgroup,
        Scope::Block,
        Scope::Cluster,
        Scope::Device,
        Scope::System,
    ];

    fn collective(kind: &CollectiveKind, scope: Scope) -> Stmt {
        Stmt::Collective {
            kind: kind.clone(),
            value: ScalarExpr::ConstInt(0, unpopped_vocab::ElementKind::U32),
            result: 0,
            scope,
        }
    }

    /// The two cannot drift: for every `(kind, scope)` pair an emitter that lifts the ruled subgroup collectives reports
    /// exactly what `collective_is_ruled` admits as lowered and everything else as `Patent`; an emitter that does not lift
    /// reports `Patent` for all of them (so `coverage` and `coverage_in(false, ..)` agree).
    #[test]
    fn coverage_in_follows_collective_is_ruled_for_every_kind_and_scope() {
        let kinds = every_kind();
        let mut ruled = 0;
        for kind in &kinds {
            for scope in SCOPES {
                let stmt = collective(kind, scope);
                let want = if collective_is_ruled(kind, scope) {
                    ruled += 1;
                    Coverage::Lowered
                } else {
                    Coverage::Patent
                };
                assert_eq!(
                    coverage_in(true, &stmt),
                    want,
                    "{kind:?} at {scope:?}, lifting"
                );
                assert_eq!(
                    coverage_in(false, &stmt),
                    Coverage::Patent,
                    "{kind:?} at {scope:?}, not lifting"
                );
                assert_eq!(
                    coverage(&stmt),
                    Coverage::Patent,
                    "{kind:?} at {scope:?}: the dialect-agnostic answer"
                );
            }
        }
        // the control: the table holds ruled and unruled pairs, so the comparison is not over one answer. The ruled pairs are the
        // subgroup-scope ones: 4 shuffles + 3 votes + 1 broadcast + 7 reductions (every `ReduceOp` but `Mean`) = 15 of the 245.
        assert_eq!(
            ruled,
            15,
            "ruled (kind, scope) pairs of {}",
            kinds.len() * SCOPES.len()
        );
    }

    /// `CollectiveTuple` is never lifted: it stays `Patent` for every emitter (a tuple state needs a combine function).
    #[test]
    fn a_collective_tuple_stays_patent_for_every_emitter() {
        let stmt = Stmt::CollectiveTuple {
            kind: CollectiveKind::ReduceWith { combine: 0 },
            values: vec![ScalarExpr::ConstInt(0, unpopped_vocab::ElementKind::U32)],
            results: vec![0],
            scope: Scope::Subgroup,
        };
        assert_eq!(coverage_in(true, &stmt), Coverage::Patent);
        assert_eq!(coverage_in(false, &stmt), Coverage::Patent);
    }
}
