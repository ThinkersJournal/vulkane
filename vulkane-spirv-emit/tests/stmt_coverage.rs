// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9f: a statement with no lowering says why (the NVIDIA-specific ones carry their reason), instead of the
//! generic "not lowered" text.

use unpopped::backend::{Backend, LowerError};
use vulkane_spirv_emit::SpirV;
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
        match SpirV.lower_kernel(&k) {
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

/// Byte-addressed places are lowered at the base's width (ROADMAP row 8h); a pun between sizes is refused by name.
#[test]
fn a_punned_raw_place_is_refused_by_name_not_lowered_to_a_wrong_address() {
    for (name, mut k) in vulkane_test_support::stmt_kernel::raw_place_kernels() {
        SpirV
            .lower_kernel(&k)
            .unwrap_or_else(|e| panic!("{name}: the same-type store lowers: {e:?}"));
        let unpopped::kernel::Stmt::Store { place, value } = &mut k.body.0[0] else {
            panic!("{name}: a one-store kernel");
        };
        match place {
            unpopped::kernel::Place::Raw { elem, .. }
            | unpopped::kernel::Place::AllocRaw { elem, .. } => {
                *elem = unpopped_vocab::ElementKind::U64
            }
            other => panic!("{name}: not a raw place: {other:?}"),
        }
        *value = unpopped::ir::ScalarExpr::ConstInt(1, unpopped_vocab::ElementKind::U64);
        unpopped::kernel::check_kernel(&k)
            .unwrap_or_else(|e| panic!("{name}: the probe kernel must be checker-valid: {e:?}"));
        match SpirV.lower_kernel(&k) {
            Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => assert!(
                detail.contains(&format!("a {name} place reading U64")),
                "{name}: {detail}"
            ),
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
        match SpirV.lower_kernel(&k) {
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

/// The 22 libm members of unpopped 0.66.0 (7 `BinaryOp`, 15 `UnaryOp`): every one is REFUSED with a typed error, never lowered and never a
/// panic. Table-driven over `libm_kernels()`: some are refused by the checker (`OpNotComputed`, naming the op), the rest by the emitter's own
/// operation gate.
#[test]
fn every_new_libm_member_is_refused_with_a_typed_error() {
    let all = vulkane_test_support::stmt_kernel::libm_kernels();
    assert_eq!(all.len(), 22, "7 binary + 15 unary members");
    for (name, k) in &all {
        match SpirV.lower_kernel(k) {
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
        let a = SpirV
            .lower_kernel(without)
            .unwrap_or_else(|e| panic!("{label}: the kernel without the hint must lower: {e:?}"));
        let b = SpirV
            .lower_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the kernel with the hint must lower: {e:?}"));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{label}: a ScheduleHint changed the emitted code"
        );
    }
    let one = SpirV.lower_kernel(&pairs[0].1).expect("lowers");
    let other = SpirV.lower_kernel(&pairs[1].1).expect("lowers");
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
        match SpirV.lower_kernel(k) {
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

/// Pointer locals (unpopped 0.75, ROADMAP U9c): `SetPtr` and `Place::Ptr` are refused BY NAME by the emitter's own gate, never
/// lowered to an address. The kernel is upstream's own `SetPtr` fixture, checker-valid, so the refusal is not the checker's.
#[test]
fn a_pointer_local_is_refused_by_name_not_lowered() {
    let fixtures = unpopped::fixtures::fixtures();
    let (_, unpopped::fixtures::Fixture::Kernel(k)) = fixtures
        .iter()
        .find(|(n, _)| *n == "SetPtr")
        .expect("upstream ships a SetPtr fixture")
    else {
        panic!("the SetPtr fixture is a kernel");
    };
    // The fixture has no launch shape, and without one the emitter refuses for that reason first.
    let mut k = k.clone();
    k.launch = Some(unpopped::exec::LaunchShape::new([1, 1, 1], [1, 1, 1]));
    unpopped::kernel::check_kernel(&k).expect("the SetPtr fixture is checker-valid");
    match SpirV.lower_kernel(&k) {
        Err(
            LowerError::UnsupportedKernel { detail }
            | LowerError::UnsupportedOp { detail }
            | LowerError::UnsupportedDtype { detail, .. },
        ) => {
            assert!(
                detail.contains("SetPtr") || detail.contains("pointer"),
                "the refusal must name the pointer statement: {detail}"
            );
            assert!(!detail.contains("check_kernel refused"), "{detail}");
        }
        other => panic!("wanted a typed refusal, got {other:?}"),
    }
}

/// `ConstInt` carries an `i128` since unpopped 0.75. A `U64` constant that does not fit an `i64` is a typed refusal that names the
/// constant, never a truncated literal; the same kernel with a constant that fits lowers.
#[test]
fn a_constant_outside_the_i64_range_is_refused_not_truncated() {
    use unpopped::exec::LaunchShape;
    use unpopped::ir::ScalarExpr;
    use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt};
    use unpopped_vocab::ElementKind::U64;
    let kernel = |v: i128| {
        let mut k = KernelFn::new(
            "wide_const",
            U64,
            vec![Param::buffer("out", U64, BufferRole::ReadWrite, Some(1))],
            vec![],
            Block(vec![Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::ConstInt(0, U64)],
                },
                value: ScalarExpr::ConstInt(v, U64),
            }]),
        );
        k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        unpopped::kernel::check_kernel(&k).expect("a checker-valid probe");
        k
    };
    let too_big = i128::from(i64::MAX) + 1;
    match SpirV.lower_kernel(&kernel(too_big)) {
        Err(e) => assert!(
            format!("{e:?}").contains(&format!("ConstInt({too_big},")),
            "the refusal must name the constant: {e:?}"
        ),
        Ok(_) => panic!("{too_big} was lowered, so it was truncated"),
    }
    SpirV
        .lower_kernel(&kernel(i128::from(i64::MAX)))
        .expect("the control: a constant that fits lowers");
}
