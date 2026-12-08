// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in GLSL: `vulkane_glsl_emit::lower_module` on a two-deep call chain with an early
//! `Return` in a callee, compiled by `glslangValidator`, validated by `spirv-val` and run on a device.

use unpopped::backend::LowerError;
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::kernel::LocalDecl;
use unpopped_vocab::ElementKind::{I64, U32};
use vulkane_test_support::call_kernel::{
    buffer_module, module, struct_module, struct_want, tuple_module, tuple_want,
};
use vulkane_test_support::{common, glslang, gpu};

#[test]
fn callees_are_written_before_their_callers() {
    let k = vulkane_glsl_emit::lower_module(&module(), 0).expect("lowers");
    let at = |s: &str| {
        k.source
            .find(s)
            .unwrap_or_else(|| panic!("{s}\n{}", k.source))
    };
    assert!(at("uint fn2(uint x0)") < at("uint fn1(uint x0, uint x1)"));
    assert!(at("uint fn1(uint x0, uint x1)") < at("void main()"));
}

#[test]
fn a_callee_is_written_once_for_each_set_of_buffers() {
    let k = vulkane_glsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    for f in [
        "void fn2_0_1(uint x0)",
        "void fn2_1_2(uint x0)",
        "void fn1_1_0(uint x0)",
    ] {
        assert_eq!(k.source.matches(f).count(), 1, "{f}\n{}", k.source);
    }
}

#[test]
fn buffer_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_glsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_buffer_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    // `gpu.run` returns the last buffer: `d`.
    let got = gpu.run("main", &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 2, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_allocation_in_a_callee_is_declined_by_name() {
    let mut m = module();
    m.fns[2].allocs.push(AllocDecl::new(
        "scratch",
        MemorySpace::Private,
        U32,
        Extent::Static(4),
    ));
    match vulkane_glsl_emit::lower_module(&m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("an allocation in a callee"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_64_bit_index_local_in_a_module_is_declined_by_name() {
    let mut m = module();
    m.fns[0].locals.push(LocalDecl::scalar(I64));
    match vulkane_glsl_emit::lower_module(&m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("64-bit index locals"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_two_deep_call_with_an_early_return_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_glsl_emit::lower_module(&module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_calls") else {
        return;
    };
    let got = gpu.run("main", &words, &[&[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        let t = t as u32;
        let want = if t < 100 { t } else { t + t + 100 };
        assert_eq!(g, want, "thread {t}\n{}", k.source);
    }
}

#[test]
fn a_call_tuple_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_glsl_emit::lower_module(&tuple_module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(
            ok,
            "{err}
{}",
            k.source
        );
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_tuple") else {
        return;
    };
    let got = gpu.run("main", &words, &[&[0u32; 256]]);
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
    let k = vulkane_glsl_emit::lower_module(&struct_module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(
            ok,
            "{err}
{}",
            k.source
        );
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_struct") else {
        return;
    };
    let got = gpu.run("main", &words, &[&[0u32; 256]]);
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
    let k = vulkane_glsl_emit::lower_module(&m, 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_arrays") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run("main", &words, &[&a]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 3, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_atomic_on_an_array_argument_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let m = vulkane_test_support::call_kernel::array_atomic_module();
    let k = vulkane_glsl_emit::lower_module(&m, 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_array_atomic") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let got = gpu.run("main", &words, &[&a]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 11, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_extern_call_below_the_entry_is_declined_by_name() {
    let m = vulkane_test_support::call_kernel::extern_module();
    unpopped::kernel::check_module(&m, 0).expect("the module is checker-valid");
    match vulkane_glsl_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => assert!(
            detail.contains("ExternCall of `fast_inc`")
                && detail.contains("symbol `__nv_inc` of `libdevice`"),
            "{detail}"
        ),
        other => panic!("wanted a typed refusal, got {other:?}"),
    }
}
