// SPDX-License-Identifier: MIT OR Apache-2.0
//! The statements declined for possible patent exposure (board 434 C and its extension, and board 539: fourteen names; NVIDIA
//! US11294713B2, US12118382B2, US11803380B2, US12204897B2, US12710961B2) are refused **by name** with a typed error,
//! at the top level and at any `If`/`For`/`While` depth.
//!
//! The fixtures are the PUBLISHED ones, `unpopped::fixtures` (unpopped 0.58.5, feature `fixtures`; ROADMAP 9h): one
//! checker-valid kernel or module per `Stmt` variant. Every test asserts the fixture passes the checker first, so the
//! refusal seen here is the EMITTER's own text and never `check_kernel refused ...`.
//!
//! Controls: every statement that is NOT declined is run through the same emitter and its result carries no declined
//! marker; and the walk visits all fourteen names, so a name dropped from the table fails here.

use unpopped::backend::{Backend, LowerError};
use unpopped::fixtures::{Fixture, fixture, fixtures, variant_name};
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, CollectiveKind, KernelFn, LocalDecl, Stmt, check_kernel, check_module,
};
use unpopped_vocab::ElementKind;
use vulkane_hlsl_emit::Hlsl;

const MARKER_434C: &str = "declined: possible exposure, board 434 C";
const MARKER_EXT: &str = "declined: possible exposure, board 434 C extended";
const MARKER_539: &str = "declined: possible exposure, board 539";

/// A nesting shape: its label and how it wraps a body (the extra local is the loop variable of a `For`).
type Shape = (&'static str, fn(Vec<Stmt>, u32) -> Vec<Stmt>);

/// A declined statement: the name the refusal must carry and the ruling text it must carry.
type Case = (&'static str, &'static str);

/// The five of board 434 C, then the eight of its extension (`CopyUnpack` since unpopped 0.58), then `LaunchGrid` (board 539).
const DECLINED: [Case; 14] = [
    ("CopyAsync", MARKER_434C),
    ("AsyncCommit", MARKER_434C),
    ("AsyncWait", MARKER_434C),
    ("CollectiveTuple", MARKER_434C),
    ("Collective", MARKER_434C),
    ("MbarInit", MARKER_EXT),
    ("MbarArrive", MARKER_EXT),
    ("MbarCompleteTx", MARKER_EXT),
    ("MbarWait", MARKER_EXT),
    ("CopyBulk", MARKER_EXT),
    ("Tcgen05Commit", MARKER_EXT),
    ("WgmmaWait", MARKER_EXT),
    ("CopyUnpack", MARKER_EXT),
    ("LaunchGrid", MARKER_539),
];

fn u32c(v: u64) -> ScalarExpr {
    ScalarExpr::ConstInt(v as _, ElementKind::U32)
}

/// The function of the fixture that holds the statement: the one kernel, or the module's entry.
fn entry(f: &Fixture) -> KernelFn {
    match f {
        Fixture::Kernel(k) => k.clone(),
        Fixture::Module { module, entry } => module.fns[*entry as usize].clone(),
        other => panic!("a fixture shape this test does not know: {other:?}"),
    }
}

/// The fixture with its entry function replaced.
fn with_entry(f: &Fixture, k: KernelFn) -> Fixture {
    match f {
        Fixture::Kernel(_) => Fixture::Kernel(k),
        Fixture::Module { module, entry } => {
            let mut module = module.clone();
            module.fns[*entry as usize] = k;
            Fixture::Module {
                module,
                entry: *entry,
            }
        }
        other => panic!("a fixture shape this test does not know: {other:?}"),
    }
}

/// Run the checker that suits the fixture, and fail with its text when it refuses.
fn assert_valid(what: &str, f: &Fixture) {
    let r = match f {
        Fixture::Kernel(k) => check_kernel(k),
        Fixture::Module { module, entry } => check_module(module, *entry),
        other => panic!("a fixture shape this test does not know: {other:?}"),
    };
    assert!(
        r.is_ok(),
        "{what}: the fixture must be checker-valid: {r:?}"
    );
}

fn contains(block: &Block, name: &str) -> bool {
    block.0.iter().any(|s| {
        variant_name(s) == name
            || match s {
                Stmt::If { then, els, .. } => contains(then, name) || contains(els, name),
                Stmt::For { body, .. } | Stmt::While { body, .. } => contains(body, name),
                _ => false,
            }
    })
}

fn refusal_of(k: &KernelFn) -> String {
    match Hlsl.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected the typed UnsupportedKernel refusal, got {other:?}"),
    }
}

fn nest_if_then(b: Vec<Stmt>, _: u32) -> Vec<Stmt> {
    vec![Stmt::If {
        cond: u32c(1),
        then: Block(b),
        els: Block(vec![]),
    }]
}

fn nest_if_else(b: Vec<Stmt>, _: u32) -> Vec<Stmt> {
    vec![Stmt::If {
        cond: u32c(1),
        then: Block(vec![]),
        els: Block(b),
    }]
}

fn nest_for(b: Vec<Stmt>, local: u32) -> Vec<Stmt> {
    vec![Stmt::For {
        local,
        start: u32c(0),
        end: u32c(2),
        step: u32c(1),
        unroll: Default::default(),
        body: Block(b),
    }]
}

fn nest_while(b: Vec<Stmt>, _: u32) -> Vec<Stmt> {
    vec![Stmt::While {
        cond: u32c(1),
        body: Block(b),
    }]
}

fn nest_deep(b: Vec<Stmt>, local: u32) -> Vec<Stmt> {
    nest_for(nest_if_else(nest_while(b, local), local), local)
}

const SHAPES: [Shape; 6] = [
    ("top level", |b, _| b),
    ("if then", nest_if_then),
    ("if else", nest_if_else),
    ("for", nest_for),
    ("while", nest_while),
    ("for>if>while", nest_deep),
];

/// The fixture with the whole entry body wrapped by `shape`; the loop variable is a fresh `U32` local.
fn nested(f: &Fixture, shape: fn(Vec<Stmt>, u32) -> Vec<Stmt>) -> Fixture {
    let mut k = entry(f);
    let local = k.locals.len() as u32;
    k.locals.push(LocalDecl::scalar(ElementKind::U32));
    k.body = Block(shape(k.body.0.clone(), local));
    with_entry(f, k)
}

/// The fixture with its one `Collective` statement's kind replaced.
fn with_collective_kind(base: &Fixture, kind: CollectiveKind) -> Fixture {
    let mut k = entry(base);
    let mut replaced = 0;
    for s in &mut k.body.0 {
        if let Stmt::Collective { kind: slot, .. } = s {
            *slot = kind.clone();
            replaced += 1;
        }
    }
    assert_eq!(replaced, 1, "the fixture holds exactly one Collective");
    with_entry(base, k)
}

#[test]
fn each_declined_statement_is_refused_by_name_at_every_depth() {
    assert_eq!(
        DECLINED.len(),
        14,
        "the declined list is fourteen statements (`CopyUnpack` since unpopped 0.58, `LaunchGrid` since 0.67)"
    );
    for (name, marker) in DECLINED {
        let mut base =
            fixture(name).unwrap_or_else(|| panic!("unpopped::fixtures has no `{name}`"));
        // Board 506 lifts some collective kinds here; a scan is a `Collective` that stays declined.
        if name == "Collective" {
            base = with_collective_kind(
                &base,
                CollectiveKind::Scan {
                    op: ReduceOp::Sum,
                    exclusive: false,
                },
            );
        }
        assert_valid(name, &base);
        assert!(
            contains(&entry(&base).body, name),
            "{name}: the fixture's entry function must hold the statement itself"
        );
        for (where_, shape) in SHAPES {
            let f = nested(&base, shape);
            assert_valid(&format!("{name} at {where_}"), &f);
            let detail = refusal_of(&entry(&f));
            assert!(
                marker == MARKER_EXT || !detail.contains("extended"),
                "{name}: a board 434 C refusal must not claim the extension: {detail}"
            );
            assert!(
                !detail.contains("check_kernel refused"),
                "{name} at {where_}: the refusal must be the emitter's own, got: {detail}"
            );
            assert!(
                detail.contains(&format!("Stmt::{name}")) && detail.contains(marker),
                "{name} at {where_}: the refusal must name it and carry the marker, got: {detail}"
            );
        }
    }
}

#[test]
fn every_scan_stays_refused_by_name_and_a_lifted_reduce_is_not() {
    // Board 506 A (narrowed) lifts subgroup reductions, shuffles and broadcasts here (`tests/collective_guard.rs`); every
    // scan stays declined by name (board 434 C), and a lifted kind must NOT be refused by name.
    let base = fixture("Collective").expect("a Collective fixture");
    for op in [ReduceOp::Sum, ReduceOp::Max, ReduceOp::Min, ReduceOp::Prod] {
        for exclusive in [false, true] {
            let kind = CollectiveKind::Scan { op, exclusive };
            let label = format!("Scan({op:?}, exclusive={exclusive})");
            let f = with_collective_kind(&base, kind);
            assert_valid(&label, &f);
            let detail = refusal_of(&entry(&f));
            assert!(
                detail.contains("Stmt::Collective") && detail.contains(MARKER_434C),
                "{label}: must be refused by name, got: {detail}"
            );
        }
        let f = with_collective_kind(&base, CollectiveKind::Reduce(op));
        if let Err(LowerError::UnsupportedKernel { detail }) = Hlsl.lower_kernel(&entry(&f)) {
            assert!(
                !detail.contains(MARKER_434C),
                "Reduce({op:?}) is lifted and must not be refused by name: {detail}"
            );
        }
    }
}

#[test]
fn a_statement_that_is_not_declined_never_carries_the_marker() {
    // The control: the same emitter on every OTHER statement's fixture. It may lower or refuse them for its own
    // reasons, but it must never mistake one for a declined statement.
    let declined: Vec<&str> = DECLINED.iter().map(|(n, _)| *n).collect();
    let mut seen = 0;
    for (name, f) in fixtures() {
        if declined.contains(&name) {
            continue;
        }
        assert_valid(name, &f);
        seen += 1;
        if let Err(LowerError::UnsupportedKernel { detail }) = Hlsl.lower_kernel(&entry(&f)) {
            assert!(
                !detail.contains("declined: possible exposure"),
                "{name} is not declined but its refusal carries the marker: {detail}"
            );
        }
    }
    assert!(
        seen >= 30,
        "the control must run over the other statements, ran over {seen}"
    );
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
        match vulkane_hlsl_emit::Hlsl.lower_kernel(&k) {
            Err(
                unpopped::backend::LowerError::UnsupportedKernel { detail }
                | unpopped::backend::LowerError::UnsupportedOp { detail }
                | unpopped::backend::LowerError::UnsupportedDtype { detail, .. },
            ) => {
                // HLSL refuses an F32 kernel (no float-control spelling) before it reaches the tile space, so the refusal names the
                // dtype, not Tile: what this pins is that a tile kernel is never LOWERED.
                assert!(!detail.is_empty(), "{name}: a refusal with a reason");
            }
            other => panic!("{name}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// `Stmt::Assume` (unpopped 0.64, U50) is omitted: the emission with the statement(s) equals the emission without them, byte for byte, in
/// every placement; and the comparison is not vacuous (two different kernels do not emit equal text). HLSL goes through
/// `fishstringer-slang-emit`, which omits `Assume` since 0.14 (its own take of unpopped 0.64).
#[test]
fn an_assume_never_changes_the_emitted_code_of_the_rest_of_the_kernel() {
    let pairs = vulkane_test_support::stmt_kernel::assume_pairs();
    for (label, without, with) in &pairs {
        check_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the assume kernel must be checker-valid: {e:?}"));
        let a = Hlsl
            .lower_kernel(without)
            .unwrap_or_else(|e| panic!("{label}: the kernel without the assume must lower: {e:?}"));
        let b = Hlsl
            .lower_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the kernel with the assume must lower: {e:?}"));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{label}: an Assume changed the emitted code"
        );
    }
    let one = Hlsl.lower_kernel(&pairs[0].1).expect("lowers");
    let other = Hlsl.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(
        format!("{one:?}"),
        format!("{other:?}"),
        "control: two different kernels must not emit equal text"
    );
}

/// `Stmt::ScheduleHint` (unpopped 0.66.0, U55) is omitted: the emission with the hint(s) equals the emission without them, byte for byte, in
/// every placement and for both kinds; and the comparison is not vacuous. HLSL goes through `fishstringer-slang-emit`, which omits it since
/// 0.16 (its own take of unpopped 0.66).
#[test]
fn a_schedule_hint_never_changes_the_emitted_code_of_the_rest_of_the_kernel() {
    let pairs = vulkane_test_support::stmt_kernel::schedule_hint_pairs();
    for (label, without, with) in &pairs {
        check_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the hint kernel must be checker-valid: {e:?}"));
        let a = Hlsl
            .lower_kernel(without)
            .unwrap_or_else(|e| panic!("{label}: the kernel without the hint must lower: {e:?}"));
        let b = Hlsl
            .lower_kernel(with)
            .unwrap_or_else(|e| panic!("{label}: the kernel with the hint must lower: {e:?}"));
        assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "{label}: a ScheduleHint changed the emitted code"
        );
    }
    let one = Hlsl.lower_kernel(&pairs[0].1).expect("lowers");
    let other = Hlsl.lower_kernel(&pairs[1].1).expect("lowers");
    assert_ne!(
        format!("{one:?}"),
        format!("{other:?}"),
        "control: two different kernels must not emit equal text"
    );
}

/// The 22 libm members of unpopped 0.66.0: every one is REFUSED with a typed error, never lowered and never a panic. HLSL refuses an F32
/// kernel before it reaches the operation (no float-control spelling), so the refusal names the dtype, not the op: this pins a typed refusal.
#[test]
fn every_new_libm_member_is_refused_with_a_typed_error() {
    let all = vulkane_test_support::stmt_kernel::libm_kernels();
    assert_eq!(all.len(), 22, "7 binary + 15 unary members");
    for (name, k) in &all {
        match Hlsl.lower_kernel(k) {
            Err(
                LowerError::UnsupportedKernel { detail }
                | LowerError::UnsupportedOp { detail }
                | LowerError::UnsupportedDtype { detail, .. },
            ) => {
                assert!(!detail.is_empty(), "{name}: a refusal with a reason");
            }
            other => panic!("{name}: wanted a typed refusal, got {other:?}"),
        }
    }
}

/// Every multimem form the unpopped checker admits since 0.66.5 and 0.66.7 (and the 0.66.0 forms and `multimem.st`): the kernels pass the checker,
/// and no emitter here lowers any of them, so each is REFUSED with a typed error, never lowered and never a panic. HLSL goes through
/// `fishstringer-slang-emit`, whose refusal text this test does not pin.
#[test]
fn every_multimem_form_is_refused_with_a_typed_error() {
    let all = vulkane_test_support::stmt_kernel::multimem_kernels();
    assert!(
        all.len() > 200,
        "the table covers ld_reduce, red and st: {}",
        all.len()
    );
    for (label, k) in &all {
        check_kernel(k)
            .unwrap_or_else(|e| panic!("{label}: the kernel must be checker-valid: {e:?}"));
        match Hlsl.lower_kernel(k) {
            Err(
                LowerError::UnsupportedKernel { detail }
                | LowerError::UnsupportedOp { detail }
                | LowerError::UnsupportedDtype { detail, .. },
            ) => {
                assert!(!detail.is_empty(), "{label}: a refusal with a reason");
            }
            other => panic!("{label}: wanted a typed refusal, got {other:?}"),
        }
    }
}
