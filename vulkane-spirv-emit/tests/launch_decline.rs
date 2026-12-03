// SPDX-License-Identifier: MIT OR Apache-2.0
//! `unpopped` 0.67's two new things are refused **by name** with a typed error: `Stmt::LaunchGrid` (board 539: possible
//! exposure to US 12,650,881 or US 12,801,436; findings, not a clearance, not legal advice) and
//! `KernelFn::max_depth` (bounded recursion; only a CUDA target spells it).

use unpopped::backend::{Backend, LowerError};
use unpopped::fixtures::{Fixture, fixture};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, KernelFn, Stmt, check_module};
use unpopped_vocab::ElementKind;
use vulkane_spirv_emit::SpirV;

fn refusal(k: &KernelFn) -> String {
    match SpirV.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected the typed UnsupportedKernel refusal, got {other:?}"),
    }
}

/// The `LaunchGrid` fixture's module and entry index, asserted checker-valid.
fn launch() -> (unpopped::kernel::Module, u32) {
    let Some(Fixture::Module { module, entry }) = fixture("LaunchGrid") else {
        panic!("unpopped::fixtures has no `LaunchGrid` module");
    };
    check_module(&module, entry).expect("the fixture is checker-valid");
    (module, entry)
}

#[test]
fn launch_grid_is_refused_by_name_at_the_top_level_and_nested() {
    let (module, entry) = launch();
    let top = module.fns[entry as usize].clone();
    let mut nested = top.clone();
    nested.body = Block(vec![Stmt::If {
        cond: ScalarExpr::ConstInt(1, ElementKind::U32),
        then: Block(vec![]),
        els: top.body.clone(),
    }]);
    for k in [top, nested] {
        let mut m = module.clone();
        m.fns[entry as usize] = k.clone();
        check_module(&m, entry).expect("checker-valid");
        let detail = refusal(&k);
        assert!(
            detail.contains("`Stmt::LaunchGrid`")
                && detail.contains("declined: possible exposure, board 539"),
            "{detail}"
        );
    }
}

#[test]
fn max_depth_is_refused_by_name_and_the_same_kernel_without_it_is_not() {
    // The callee of the fixture is a plain one-store kernel: the control.
    let (module, entry) = launch();
    let plain = module.fns[1 - entry as usize].clone();
    if let Err(LowerError::UnsupportedKernel { detail }) = SpirV.lower_kernel(&plain) {
        assert!(!detail.contains("max_depth"), "{detail}");
    }
    let detail = refusal(&plain.with_max_depth(4));
    assert!(
        detail.contains("`KernelFn::max_depth`") && detail.contains("declined by name"),
        "{detail}"
    );
    assert!(!detail.contains("possible exposure"), "{detail}");
}
