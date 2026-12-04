// SPDX-License-Identifier: MIT OR Apache-2.0
//! Board 506 "A" (narrowed; CireSnave 2026-11-26): the HLSL arm lowers integer subgroup `Reduce` (Sum, Prod, Max, Min, And, Or,
//! Xor), `Shuffle` and `Broadcast` through `fishstringer-slang-emit`'s plain HLSL entry, behind two `#error` guards (SPIR-V and
//! `slangc`). `Vote` stays declined by name here (vote hold), as do scans, user combines, `CollectiveTuple` and block scope.
//! "Outside as read" is a reading of public documents, not a clearance; no attorney; findings, not advice.
//!
//! The compiler tests need `dxc` / `slangc`; without one they print a SKIP line, or fail under `VULKANE_REQUIRE_DXC` /
//! `VULKANE_REQUIRE_SLANGC`. Behaviour on a device is UNMEASURED.

use std::process::Command;

use unpopped::backend::{Backend, LowerError};
use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::fixtures::divergent_fixtures;
use unpopped::ir::{ReduceOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, ShuffleMode, Stmt,
    VoteKind, check_kernel,
};
use unpopped_vocab::ElementKind;
use vulkane_hlsl_emit::{Hlsl, kernel_dxc_args};

const MARKER_434C: &str = "declined: possible exposure, board 434 C";
const GUARD_SPIRV: &str = "subgroup collectives are declined for SPIR-V (board 506)";
const GUARD_SLANG: &str = "subgroup collectives are declined for non-HLSL targets (board 506)";

fn c(v: i64, t: ElementKind) -> ScalarExpr {
    ScalarExpr::ConstInt(v as _, t)
}

/// `out[tid] = collective(a[tid])` over one 32-thread block with subgroup size 32.
fn kernel(t: ElementKind, kind: CollectiveKind, scope: Scope, result: ElementKind) -> KernelFn {
    let buf = |b| Place::Logical {
        buffer: b,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    let mut k = KernelFn::new(
        "coll",
        t,
        vec![
            Param::buffer("a", t, BufferRole::Read, Some(1)),
            Param::buffer("out", result, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(t), LocalDecl::scalar(result)],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: buf(0),
            },
            Stmt::Collective {
                kind,
                value: ScalarExpr::Local(0),
                result: 1,
                scope,
            },
            Stmt::Store {
                place: buf(1),
                value: ScalarExpr::Local(1),
            },
        ]),
    );
    k = k.with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k
}

fn lifted() -> Vec<(CollectiveKind, ElementKind, &'static str)> {
    use CollectiveKind as C;
    let (u, i) = (ElementKind::U32, ElementKind::I32);
    let mut out = vec![
        (C::Reduce(ReduceOp::Sum), u, "WaveActiveSum("),
        (C::Reduce(ReduceOp::Prod), u, "WaveActiveProduct("),
        (C::Reduce(ReduceOp::Max), i, "WaveActiveMax("),
        (C::Reduce(ReduceOp::Min), i, "WaveActiveMin("),
        (C::Reduce(ReduceOp::And), u, "WaveActiveBitAnd("),
        (C::Reduce(ReduceOp::Or), i, "(int)WaveActiveBitOr((uint)"),
        (C::Reduce(ReduceOp::Xor), u, "WaveActiveBitXor("),
        (C::Broadcast { lane: c(3, u) }, u, "WaveReadLaneAt("),
    ];
    for mode in [
        ShuffleMode::Idx,
        ShuffleMode::Up,
        ShuffleMode::Down,
        ShuffleMode::Xor,
    ] {
        let kind = C::Shuffle {
            mode,
            operand: c(1, u),
        };
        out.push((kind, u, "WaveReadLaneAt("));
    }
    out
}

fn sum_kernel() -> KernelFn {
    let u = ElementKind::U32;
    kernel(u, CollectiveKind::Reduce(ReduceOp::Sum), Scope::Subgroup, u)
}

fn refusal(k: &KernelFn) -> String {
    match Hlsl.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected a typed UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn each_lifted_kind_lowers_to_its_wave_intrinsic_behind_both_guards() {
    for (kind, t, call) in lifted() {
        let k = kernel(t, kind.clone(), Scope::Subgroup, t);
        check_kernel(&k).expect("checker-valid");
        let g = Hlsl
            .lower_kernel(&k)
            .unwrap_or_else(|e| panic!("{kind:?}: {e:?}"));
        assert!(
            g.source.starts_with("#ifdef __spirv__\n#error"),
            "{}",
            g.source
        );
        assert!(g.source.contains(GUARD_SPIRV) && g.source.contains(GUARD_SLANG));
        assert!(
            g.source.contains("#ifdef __SLANG__\n#error"),
            "{}",
            g.source
        );
        assert!(g.source.contains(call), "{kind:?}: {call} in\n{}", g.source);
        assert!(g.source.contains("[WaveSize(32)]"), "{}", g.source);
        assert!(!g.source.contains("__target_switch"), "{}", g.source);
        let args = kernel_dxc_args(&k);
        assert!(
            !args
                .iter()
                .any(|a| a.contains("spirv") || a.contains("target-env")),
            "{args:?}"
        );
    }
}

#[test]
fn votes_scans_user_forms_and_block_scope_stay_declined_by_name() {
    let u = ElementKind::U32;
    let mut cases = vec![
        (CollectiveKind::Vote(VoteKind::All), Scope::Subgroup),
        (CollectiveKind::Vote(VoteKind::Any), Scope::Subgroup),
        (CollectiveKind::Reduce(ReduceOp::Sum), Scope::Block),
    ];
    for exclusive in [false, true] {
        let scan = CollectiveKind::Scan {
            op: ReduceOp::Sum,
            exclusive,
        };
        cases.push((scan, Scope::Subgroup));
    }
    for (kind, scope) in cases {
        let detail = refusal(&kernel(u, kind.clone(), scope, u));
        assert!(
            detail.contains("Stmt::Collective") && detail.contains(MARKER_434C),
            "{kind:?} {scope:?}: {detail}"
        );
    }
}

#[test]
fn float_and_16_bit_collective_kernels_are_declined() {
    for t in [ElementKind::F32, ElementKind::U16] {
        let k = kernel(t, CollectiveKind::Reduce(ReduceOp::Sum), Scope::Subgroup, t);
        let detail = refusal(&k);
        assert!(!detail.is_empty(), "{t:?}");
    }
}

#[test]
fn a_divergent_placement_is_refused() {
    let all = divergent_fixtures();
    assert!(!all.is_empty());
    for (name, k, _) in all {
        assert!(Hlsl.lower_kernel(&k).is_err(), "{name}");
    }
}

/// `Some((accepted, stderr))` of one compiler run on `source`; `None` when the tool is absent and not required.
fn compile(tool: &str, require: &str, source: &str, args: &[&str]) -> Option<(bool, String)> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("k.hlsl");
    std::fs::write(&path, source).expect("write");
    let out = Command::new(tool)
        .args(args)
        .arg(&path)
        .current_dir(dir.path())
        .output();
    match out {
        Ok(o) => Some((
            o.status.success(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        )),
        Err(e) => {
            assert!(
                std::env::var_os(require).is_none(),
                "{require} is set but `{tool}` could not be run: {e}"
            );
            eprintln!("SKIP: `{tool}` could not be run: {e}");
            None
        }
    }
}

#[test]
fn dxc_takes_the_text_for_dxil_and_the_guard_refuses_spirv() {
    for (kind, t, _) in lifted() {
        let g = Hlsl
            .lower_kernel(&kernel(t, kind.clone(), Scope::Subgroup, t))
            .expect("lowers");
        let dxil = ["-T", "cs_6_6", "-E", g.name.as_str(), "-Fo", "k.bin"];
        let spirv = [&dxil[..], &["-spirv", "-fspv-target-env=vulkan1.1"]].concat();
        let Some((ok, err)) = compile("dxc", "VULKANE_REQUIRE_DXC", &g.source, &dxil) else {
            return;
        };
        assert!(ok, "{kind:?}: DXIL: {err}\n{}", g.source);
        let (ok, err) = compile("dxc", "VULKANE_REQUIRE_DXC", &g.source, &spirv).expect("dxc ran");
        assert!(!ok && err.contains(GUARD_SPIRV), "{kind:?}: {ok} {err}");
        // The control: without the guard the same text compiles to SPIR-V, so the rejection above is the guard's.
        let bare = &g.source[g.source.find("// Generated").expect("header")..];
        let (ok, err) = compile("dxc", "VULKANE_REQUIRE_DXC", bare, &spirv).expect("dxc ran");
        assert!(ok, "{kind:?}: unguarded control: {err}");
    }
}

#[test]
fn slangc_is_refused_by_the_second_guard() {
    let g = Hlsl.lower_kernel(&sum_kernel()).expect("lowers");
    let args = [
        "-lang",
        "hlsl",
        "-target",
        "spirv",
        "-stage",
        "compute",
        "-entry",
        g.name.as_str(),
        "-o",
        "k.spv",
    ];
    let Some((ok, err)) = compile("slangc", "VULKANE_REQUIRE_SLANGC", &g.source, &args) else {
        return;
    };
    assert!(!ok && err.contains(GUARD_SLANG), "{ok} {err}");
    let bare = &g.source[g.source.find("// Generated").expect("header")..];
    let (ok, err) = compile("slangc", "VULKANE_REQUIRE_SLANGC", bare, &args).expect("slangc ran");
    assert!(ok, "unguarded control: {err}");
}
