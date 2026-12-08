// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in HLSL: `vulkane_hlsl_emit::lower_module`, compiled by `dxc`, validated by
//! `spirv-val` and run on a device.

use std::io::Write;
use std::process::{Command, Stdio};

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::exec::ExecId;
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{LocalDecl, Module, Stmt};
use unpopped_vocab::ElementKind::{F32, U16};
use vulkane_test_support::call_kernel::{
    buffer_module, module, struct_module, struct_want, tuple_module, tuple_want,
};
use vulkane_test_support::{common, gpu};

/// `dxc` to SPIR-V, then `spirv-val`; `None` when `dxc` is absent and not required.
fn words(k: &GeneratedKernel) -> Option<Vec<u32>> {
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.hlsl"), dir.path().join("k.spv"));
    std::fs::write(&src, &k.source).unwrap();
    let out = Command::new("dxc")
        .args([
            "-T",
            "cs_6_2",
            "-E",
            &k.name,
            "-spirv",
            "-fspv-target-env=vulkan1.1",
        ])
        .arg(&src)
        .arg("-Fo")
        .arg(&spv)
        .output();
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            assert!(
                std::env::var_os("VULKANE_REQUIRE_DXC").is_none(),
                "VULKANE_REQUIRE_DXC is set but `dxc` could not be run: {e}"
            );
            return None;
        }
    };
    assert!(
        out.status.success(),
        "dxc failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stderr),
        k.source
    );
    let bytes = std::fs::read(&spv).unwrap();
    let val = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            let _ = c.stdin.take().expect("piped stdin").write_all(&bytes);
            c.wait_with_output()
        });
    match val {
        Ok(o) => assert!(
            o.status.success(),
            "spirv-val:\n{}\n{}",
            String::from_utf8_lossy(&o.stderr),
            k.source
        ),
        Err(e) => assert!(
            std::env::var_os("VULKANE_REQUIRE_SPIRV_VAL").is_none(),
            "VULKANE_REQUIRE_SPIRV_VAL is set but `spirv-val` could not be run: {e}"
        ),
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect(),
    )
}

fn two_deep(m: &Module, tag: &str) {
    common::require_serialization_lock();
    let k = vulkane_hlsl_emit::lower_module(m, 0).expect("lowers");
    let Some(words) = words(&k) else {
        return;
    };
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
    two_deep(&module(), "hlsl_module_calls");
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
    two_deep(&m, "hlsl_module_callee_exec");
}

#[test]
fn buffer_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_hlsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    assert!(!k.source.contains("16bit"), "{}", k.source);
    let Some(words) = words(&k) else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open("hlsl_module_buffer_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    // `gpu.run` returns the last buffer: `d`.
    let got = gpu.run(&k.name, &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 2, "thread {t}\n{}", k.source);
    }
}

/// The per-function declines reach a callee, not only the entry.
#[test]
fn a_float_or_16_bit_callee_is_declined_by_name() {
    for (elem, said) in [(F32, "SignedZeroInfNanPreserve"), (U16, "8- and 16-bit")] {
        let mut m = module();
        m.fns[2].locals.push(LocalDecl::scalar(elem));
        match vulkane_hlsl_emit::lower_module(&m, 0) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(
                    detail.contains(said) && detail.contains("`double`"),
                    "{detail}"
                )
            }
            other => panic!("{elem:?}: {other:?}"),
        }
    }
}

#[test]
fn a_call_tuple_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_hlsl_emit::lower_module(&tuple_module(), 0).expect("lowers");
    let Some(words) = words(&k) else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open("hlsl_module_tuple") else {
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
    let k = vulkane_hlsl_emit::lower_module(&struct_module(), 0).expect("lowers");
    let Some(words) = words(&k) else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open("hlsl_module_struct") else {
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
    let k = vulkane_hlsl_emit::lower_module(&m, 0).expect("lowers");
    let Some(words) = words(&k) else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open("hlsl_module_arrays") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run(&k.name, &words, &[&a]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 3, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_atomic_on_an_array_argument_is_declined_by_name() {
    let m = vulkane_test_support::call_kernel::array_atomic_module();
    match vulkane_hlsl_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("atomic op Add has no spelling"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_extern_call_below_the_entry_is_declined_by_name() {
    let m = vulkane_test_support::call_kernel::extern_module();
    unpopped::kernel::check_module(&m, 0).expect("the module is checker-valid");
    match vulkane_hlsl_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => assert!(
            detail.contains("ExternCall of `fast_inc`")
                && detail.contains("symbol `__nv_inc` of `libdevice`"),
            "{detail}"
        ),
        other => panic!("wanted a typed refusal, got {other:?}"),
    }
}
