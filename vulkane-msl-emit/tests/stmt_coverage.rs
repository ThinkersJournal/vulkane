// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9f: a statement with no lowering says why (the NVIDIA-specific ones carry their reason), instead of the
//! generic "not lowered" text.

use unpopped::backend::{Backend, LowerError};
use vulkane_msl_emit::Msl;
use vulkane_test_support::stmt_kernel;

#[test]
fn an_nvidia_specific_statement_is_refused_by_name_with_its_reason() {
    for (name, stmt, phrase) in stmt_kernel::nvidia_unit_statements() {
        // The one-statement kernel passes the kernel checker, so the refusal below is the emitter's own classification.
        let k = stmt_kernel::kernel_with(stmt.clone());
        assert!(
            unpopped::kernel::check_kernel(&k).is_ok(),
            "{name}: {:?}",
            unpopped::kernel::check_kernel(&k)
        );
        match Msl.lower_kernel(&k) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(
                    !detail.contains("check_kernel refused")
                        && detail.contains(&format!("Stmt::{name}"))
                        && detail.contains("NVIDIA-specific")
                        && detail.contains(phrase),
                    "{name}: {detail}"
                );
            }
            other => panic!("{name}: wanted an UnsupportedKernel, got {other:?}"),
        }
    }
}

/// Byte-addressed places are lowered at the base's own 32-bit type (ROADMAP row 8h); a pun between sizes is refused by name.
#[test]
fn a_punned_raw_place_is_refused_by_name_not_lowered_to_a_wrong_address() {
    for (name, mut k) in vulkane_test_support::stmt_kernel::raw_place_kernels() {
        Msl.lower_kernel(&k)
            .unwrap_or_else(|e| panic!("{name}: the same-type store lowers: {e:?}"));
        let unpopped::kernel::Stmt::Store { place, value } = &mut k.body.0[0] else {
            panic!("{name}: a one-store kernel");
        };
        match place {
            unpopped::kernel::Place::Raw { elem, .. }
            | unpopped::kernel::Place::AllocRaw { elem, .. } => {
                *elem = unpopped_vocab::ElementKind::U64;
            }
            other => panic!("{name}: not a raw place: {other:?}"),
        }
        *value = unpopped::ir::ScalarExpr::ConstInt(1, unpopped_vocab::ElementKind::U64);
        unpopped::kernel::check_kernel(&k)
            .unwrap_or_else(|e| panic!("{name}: the probe kernel must be checker-valid: {e:?}"));
        match Msl.lower_kernel(&k) {
            Err(
                unpopped::backend::LowerError::UnsupportedKernel { detail }
                | unpopped::backend::LowerError::UnsupportedOp { detail }
                | unpopped::backend::LowerError::UnsupportedDtype { detail, .. },
            ) => assert!(detail.contains(name), "{name}: {detail}"),
            other => panic!("{name}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// The tile statements and the `Tile` space of unpopped 0.62: a checker-valid kernel with a tile allocation is refused BY NAME by the
/// emitter's own gate (the allocation arm), not by the checker and not by the generic "not a shared array" text.
#[test]
fn the_tile_statements_and_a_tile_space_are_refused_by_name() {
    for name in [
        "TileLoad",
        "TileMma",
        "TileFill",
        "TileConvert",
        "TileStore",
    ] {
        let unpopped::fixtures::Fixture::Kernel(k) =
            unpopped::fixtures::fixture(name).expect("a fixture of unpopped 0.62")
        else {
            panic!("{name}: a kernel fixture");
        };
        unpopped::kernel::check_kernel(&k)
            .unwrap_or_else(|e| panic!("{name}: the fixture must be checker-valid: {e:?}"));
        match Msl.lower_kernel(&k) {
            Err(
                unpopped::backend::LowerError::UnsupportedKernel { detail }
                | unpopped::backend::LowerError::UnsupportedOp { detail }
                | unpopped::backend::LowerError::UnsupportedDtype { detail, .. },
            ) => {
                assert!(
                    detail.contains("Tile")
                        && !detail.contains("check_kernel refused")
                        && !detail.contains("checker refuses"),
                    "{name}: the emitter's own refusal must name the Tile space: {detail}"
                );
            }
            other => panic!("{name}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// `Stmt::Assume` (unpopped 0.64, U50) is omitted: the emission with the statement(s) equals the emission without them, byte for byte, in
/// every placement; and the comparison is not vacuous (two different kernels do not emit equal text).
#[test]
fn an_assume_never_changes_the_emitted_code_of_the_rest_of_the_kernel() {
    let pairs = vulkane_test_support::stmt_kernel::assume_pairs();
    for (label, without, with) in &pairs {
        unpopped::kernel::check_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the assume kernel must be checker-valid: {e:?}"));
        let a = Msl
            .lower_kernel(without)
            .unwrap_or_else(|e| panic!("{label}: the kernel without the assume must lower: {e:?}"));
        let b = Msl
            .lower_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the kernel with the assume must lower: {e:?}"));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{label}: an Assume changed the emitted code"
        );
    }
    let one = Msl.lower_kernel(&pairs[0].1).expect("lowers");
    let other = Msl.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(
        format!("{one:?}"),
        format!("{other:?}"),
        "control: two different kernels must not emit equal text"
    );
}

/// The 22 libm members of unpopped 0.66.0 (7 `BinaryOp`, 15 `UnaryOp`): every one is REFUSED with a typed error, never lowered and never a
/// panic. Table-driven over `libm_kernels()`: some are refused by the checker (`OpNotComputed`, naming the op), the rest by the emitter's own
/// operation gate.
#[test]
fn every_new_libm_member_is_refused_with_a_typed_error() {
    let all = vulkane_test_support::stmt_kernel::libm_kernels();
    assert_eq!(all.len(), 22, "7 binary + 15 unary members");
    for (name, k) in &all {
        match Msl.lower_kernel(k) {
            Err(
                unpopped::backend::LowerError::UnsupportedKernel { detail }
                | unpopped::backend::LowerError::UnsupportedOp { detail }
                | unpopped::backend::LowerError::UnsupportedDtype { detail, .. },
            ) => {
                assert!(
                    detail.contains(name),
                    "{name}: the refusal must name the operation: {detail}"
                );
            }
            other => panic!("{name}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// `Stmt::ScheduleHint` (unpopped 0.66.0, U55) is omitted: the emission with the hint(s) equals the emission without them, byte for byte, in
/// every placement and for both kinds; and the comparison is not vacuous (two different kernels do not emit equal text).
#[test]
fn a_schedule_hint_never_changes_the_emitted_code_of_the_rest_of_the_kernel() {
    let pairs = vulkane_test_support::stmt_kernel::schedule_hint_pairs();
    for (label, without, with) in &pairs {
        unpopped::kernel::check_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the hint kernel must be checker-valid: {e:?}"));
        let a = Msl
            .lower_kernel(without)
            .unwrap_or_else(|e| panic!("{label}: the kernel without the hint must lower: {e:?}"));
        let b = Msl
            .lower_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the kernel with the hint must lower: {e:?}"));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{label}: a ScheduleHint changed the emitted code"
        );
    }
    let one = Msl.lower_kernel(&pairs[0].1).expect("lowers");
    let other = Msl.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(
        format!("{one:?}"),
        format!("{other:?}"),
        "control: two different kernels must not emit equal text"
    );
}

/// Every multimem form the unpopped checker admits since 0.66.5 and 0.66.7 (64-bit integer and `F64` `ld_reduce` and `red`, `And`/`Or`/`Xor`,
/// `Relaxed` `red`, `Block`/`Device` scope, plus the 0.66.0 forms and `multimem.st`): the kernels pass the checker, and no emitter here lowers
/// any of them, so each is REFUSED with a typed error, never lowered and never a panic.
#[test]
fn every_multimem_form_is_refused_with_a_typed_error() {
    let all = vulkane_test_support::stmt_kernel::multimem_kernels();
    assert!(
        all.len() > 200,
        "the table covers ld_reduce, red and st: {}",
        all.len()
    );
    for (label, k) in &all {
        unpopped::kernel::check_kernel(k)
            .unwrap_or_else(|e| panic!("{label}: the kernel must be checker-valid: {e:?}"));
        match Msl.lower_kernel(k) {
            Err(
                unpopped::backend::LowerError::UnsupportedKernel { detail }
                | unpopped::backend::LowerError::UnsupportedOp { detail }
                | unpopped::backend::LowerError::UnsupportedDtype { detail, .. },
            ) => {
                assert!(
                    detail.contains("Multicast")
                        || detail.contains("Release")
                        || detail.contains("multimem"),
                    "{label}: the refusal must name the multimem form (or its memory order): {detail}"
                );
            }
            other => panic!("{label}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// ROADMAP 8w: the `coverage` table and the emitter agree. For every ruled kind (and `Ballot`, which `collective_is_ruled` admits) at
/// subgroup scope, `coverage_in(true, ..)` says Lowered and this emitter lowers the kernel, so the table cannot say
/// "declined for exposure" where the emitter lowers (the stale answer of #186 and #195), nor the reverse.
#[test]
fn the_coverage_table_agrees_with_this_emitter_on_every_ruled_collective() {
    use unpopped::kernel::{CollectiveKind, Stmt, VoteKind};
    use vulkane_kernel_text::{Coverage, coverage_in};
    let mut kinds = vulkane_test_support::collective_kernel::kinds();
    kinds.push(("vote_ballot", CollectiveKind::Vote(VoteKind::Ballot)));
    for (name, kind) in kinds {
        let k = vulkane_test_support::collective_kernel::kernel(kind);
        let stmt = k
            .body
            .0
            .iter()
            .find(|s| matches!(s, Stmt::Collective { .. }))
            .expect("the kernel holds its collective")
            .clone();
        assert_eq!(
            coverage_in(true, &stmt),
            Coverage::Lowered,
            "{name}: the table"
        );
        let lowered = Msl.lower_kernel(&k);
        if name == "vote_ballot" {
            // KNOWN DIVERGENCE (stated, not hidden): `collective_is_ruled` admits `Ballot` (so the table says Lowered: it is not
            // refused for exposure), but MSL declines it for a different reason, an unmeasured `simd_vote` mask conversion.
            // When MSL lowers it this arm fails and the exception is deleted.
            assert!(
                matches!(&lowered, Err(LowerError::UnsupportedKernel { detail }) if detail.contains("Ballot")),
                "vote_ballot: MSL declines Ballot as unmeasured ({lowered:?})"
            );
            continue;
        }
        assert!(lowered.is_ok(), "{name}: the emitter ({lowered:?})");
    }
}

/// A constant outside the `i64` range is a typed refusal that names it, never a truncated literal;
/// the same kernel with a constant that fits lowers.
#[test]
fn a_constant_outside_the_i64_range_is_refused_not_truncated() {
    use unpopped::backend::Backend as _;
    use unpopped_vocab::ElementKind::U64;
    use vulkane_test_support::wide_const_kernel::kernel;
    let too_big = i128::from(i64::MAX) + 1;
    match vulkane_msl_emit::Msl.lower_kernel(&kernel(U64, too_big)) {
        Err(e) => assert!(
            format!("{e:?}").contains(&format!(
                "ConstInt({too_big}, U64) is outside the i64 range"
            )),
            "the refusal must name the constant: {e:?}"
        ),
        Ok(g) => panic!("{too_big} was lowered, so it was truncated:\n{}", g.source),
    }
    vulkane_msl_emit::Msl
        .lower_kernel(&kernel(U64, i128::from(i64::MAX)))
        .expect("the control: a constant that fits lowers");
}
