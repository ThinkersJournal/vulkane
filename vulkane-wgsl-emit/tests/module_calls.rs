// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in WGSL: `vulkane_wgsl_emit::lower_module`, validated by naga, compiled to SPIR-V by
//! naga and run on a device.

use unpopped::exec::ExecId;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Module, Stmt};
use vulkane_test_support::call_kernel::{
    buffer_module, module, struct_module, struct_want, tuple_module, tuple_want,
};
use vulkane_test_support::{common, gpu};

fn words(source: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}\n{source}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .expect("naga writes SPIR-V")
}

fn two_deep(m: &Module, tag: &str) {
    common::require_serialization_lock();
    let k = vulkane_wgsl_emit::lower_module(m, 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open(tag) else {
        return;
    };
    let got = gpu.run(&k.name, &words, &[&[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        let t = t as u32;
        let want = if t < 100 { t } else { t + t + 100 };
        assert_eq!(g, want, "thread {t}\n{}", k.source);
    }
}

#[test]
fn a_two_deep_call_with_an_early_return_matches_the_host_on_a_device() {
    two_deep(&module(), "wgsl_module_calls");
}

/// `double` is only reached with the thread's own index, so reading the builtin there gives the same result.
#[test]
fn a_callee_reads_the_thread_index_on_a_device() {
    let mut m = module();
    m.fns[2].body.0[0] = Stmt::Let {
        local: 1,
        init: E::Add(
            Box::new(E::Local(0)),
            Box::new(E::Exec(ExecId::ThreadIdx(0))),
        ),
    };
    two_deep(&m, "wgsl_module_callee_exec");
}

#[test]
fn buffer_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_wgsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_buffer_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    // `gpu.run` returns the last buffer: `d`.
    let got = gpu.run(&k.name, &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 2, "thread {t}\n{}", k.source);
    }
}

/// `bump` (reached under two bindings) adds 10 to `dst[i]` atomically after storing it, so `b` and `d` are atomic
/// through the callee alone, and `twice`'s caller reads `b` back.
#[test]
fn an_atomic_in_a_callee_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let m = vulkane_test_support::call_kernel::buffer_atomic_module();
    let k = vulkane_wgsl_emit::lower_module(&m, 0).expect("lowers");
    for decl in ["b1: array<atomic<u32>>", "b2: array<atomic<u32>>"] {
        assert!(
            k.source.contains(decl),
            "{decl}
{}",
            k.source
        );
    }
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_atomic_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run(&k.name, &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        // b[t] = a[t] + 1 + 10, then d[t] = b[t] + 1 + 10.
        assert_eq!(
            g,
            a[t] + 22,
            "thread {t}
{}",
            k.source
        );
    }
}

#[test]
fn a_call_tuple_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_wgsl_emit::lower_module(&tuple_module(), 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_tuple") else {
        return;
    };
    let got = gpu.run(&k.name, &words, &[&[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(
            g,
            tuple_want(t as u32),
            "thread {t}
{}",
            k.source
        );
    }
}

#[test]
fn a_struct_argument_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_wgsl_emit::lower_module(&struct_module(), 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_struct") else {
        return;
    };
    let got = gpu.run(&k.name, &words, &[&[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(
            g,
            struct_want(t as u32),
            "thread {t}
{}",
            k.source
        );
    }
}

#[test]
fn array_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let m = vulkane_test_support::call_kernel::array_module();
    let k = vulkane_wgsl_emit::lower_module(&m, 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_arrays") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run(&k.name, &words, &[&a]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 3, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_atomic_on_an_array_argument_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let m = vulkane_test_support::call_kernel::array_atomic_module();
    let k = vulkane_wgsl_emit::lower_module(&m, 0).expect("lowers");
    let words = words(&k.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_module_array_atomic") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run(&k.name, &words, &[&a]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 11, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_extern_call_below_the_entry_is_declined_by_name() {
    let m = vulkane_test_support::call_kernel::extern_module();
    unpopped::kernel::check_module(&m, 0).expect("the module is checker-valid");
    match vulkane_wgsl_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => assert!(
            detail.contains("ExternCall of `fast_inc`")
                && detail.contains("symbol `__nv_inc` of `libdevice`"),
            "{detail}"
        ),
        other => panic!("wanted a typed refusal, got {other:?}"),
    }
}
