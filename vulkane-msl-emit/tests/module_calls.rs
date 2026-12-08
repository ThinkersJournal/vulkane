// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in MSL: `vulkane_msl_emit::lower_module` text. The same two modules are compiled and run
//! by the Metal CI job (`metal_device.rs`).

use unpopped::backend::LowerError;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::Stmt;
use vulkane_test_support::call_kernel::{buffer_module, module, struct_module, tuple_module};

#[test]
fn a_function_takes_the_builtins_and_is_written_before_the_kernel() {
    let t = vulkane_msl_emit::lower_module(&module(), 0)
        .expect("lowers")
        .source;
    let at = |s: &str| t.find(s).unwrap_or_else(|| panic!("{s}\n{t}"));
    let inner = at("uint fn2(uint3 tid, uint3 gid, uint x0)");
    let outer = at("uint fn1(uint3 tid, uint3 gid, uint x0, uint x1)");
    assert!(inner < outer && outer < at("kernel void calls("));
    at("fn2(tid, gid, l0);");
}

#[test]
fn a_function_takes_its_buffers_with_the_entry_access() {
    let t = vulkane_msl_emit::lower_module(&buffer_module(), 0)
        .expect("lowers")
        .source;
    // `b0` is `Read` in the entry, so it stays `const` through every function.
    for s in [
        "void fn2_0_1(uint3 tid, uint3 gid, device const uint* b0, device uint* b1, uint x0)",
        "void fn1_1_0(uint3 tid, uint3 gid, device const uint* b0, device uint* b1, uint x0)",
        "fn1_1_0(tid, gid, b0, b1, l0);",
        "fn2_1_2(tid, gid, b1, b2, l0);",
    ] {
        assert!(t.contains(s), "{s}\n{t}");
    }
}

#[test]
fn a_subgroup_id_in_a_callee_is_declined_by_name() {
    let mut m = module();
    m.fns[0].launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]).with_subgroup(1, 128));
    m.fns[2].body.0[0] = Stmt::Let {
        local: 1,
        init: E::Exec(ExecId::LaneId),
    };
    match vulkane_msl_emit::lower_module(&m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("subgroup id in a callee"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn further_values_go_to_thread_references() {
    let t = vulkane_msl_emit::lower_module(&tuple_module(), 0)
        .expect("lowers")
        .source;
    for s in [
        "uint fn1(uint3 tid, uint3 gid, uint x0, uint x1, thread uint& o1)",
        "o1 = l3;",
        "l1 = fn1(tid, gid, l0, 100u, l2);",
    ] {
        assert!(
            t.contains(s),
            "{s}
{t}"
        );
    }
}

#[test]
fn an_atomic_in_a_module_is_declined_by_name() {
    use unpopped::kernel::{AtomicOp, BufferRole, MemoryOrder, Param, Place, Stmt};
    let mut m = buffer_module();
    for (f, p) in [(0, 2), (1, 0), (2, 1)] {
        let u32 = unpopped_vocab::ElementKind::U32;
        m.fns[f].params[p] = Param::buffer("rw", u32, BufferRole::ReadWrite, None);
    }
    m.fns[2].body.0.push(Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: Place::Logical {
            buffer: 1,
            coords: vec![unpopped::ir::ScalarExpr::Local(0)],
        },
        value: unpopped::ir::ScalarExpr::ConstInt(1, unpopped_vocab::ElementKind::U32),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: unpopped::exec::Scope::Device,
    });
    match vulkane_msl_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("atomics in a module"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_struct_argument_is_passed_as_its_fields() {
    let t = vulkane_msl_emit::lower_module(&struct_module(), 0)
        .expect("lowers")
        .source;
    for s in [
        "uint fn1(uint3 tid, uint3 gid, uint x0, uint x1, uint x2)",
        "l2 = fn1(tid, gid, 7u, l0, 100u);",
        "l3 = fn1(tid, gid, 3u, l1, l0);",
    ] {
        assert!(
            t.contains(s),
            "{s}
{t}"
        );
    }
}

#[test]
fn a_function_takes_the_arrays_in_their_address_spaces() {
    let m = vulkane_test_support::call_kernel::array_module();
    let t = vulkane_msl_emit::lower_module(&m, 0)
        .expect("lowers")
        .source;
    for s in [
        "void fn2_a0_a1(uint3 tid, uint3 gid, threadgroup uint* a0, thread uint* a1, uint x0)",
        "fn2_a0_a1(tid, gid, a0, a1, l0);",
    ] {
        assert!(t.contains(s), "{s}\n{t}");
    }
}
