// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in SPIR-V: `vulkane_spirv_emit::lower_module` on the same modules as the GLSL test,
//! validated by `spirv-val` and run on a device.

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped_vocab::ElementKind::U32;
use vulkane_test_support::call_kernel::{
    buffer_module, module, struct_module, struct_want, tuple_module, tuple_want,
};
use vulkane_test_support::{common, glslang, gpu};

/// The words of `k`, validated where `spirv-val` is present.
fn words(k: &GeneratedKernel) -> Vec<u32> {
    let words = k.words().expect("words").to_vec();
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    words
}

#[test]
fn a_callee_is_written_once_for_each_set_of_buffers() {
    let k = vulkane_spirv_emit::lower_module(&buffer_module(), 0).expect("lowers");
    words(&k);
    for f in ["\"fn2_0_1\"", "\"fn2_1_2\"", "\"fn1_1_0\""] {
        assert_eq!(k.source.matches(f).count(), 1, "{f}\n{}", k.source);
    }
    assert_eq!(
        k.source.matches("OpFunctionCall").count(),
        3,
        "{}",
        k.source
    );
}

#[test]
fn buffer_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_spirv_emit::lower_module(&buffer_module(), 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_buffer_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    // `gpu.run` returns the last buffer: `d`.
    let got = gpu.run(&k.name, &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 2, "thread {t}\n{}", k.source);
    }
}

#[test]
fn a_two_deep_call_with_an_early_return_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_spirv_emit::lower_module(&module(), 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_calls") else {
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
fn an_allocation_in_a_callee_is_declined_by_name() {
    let mut m = module();
    m.fns[2].allocs.push(AllocDecl::new(
        "scratch",
        MemorySpace::Private,
        U32,
        Extent::Static(4),
    ));
    match vulkane_spirv_emit::lower_module(&m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("an allocation in a callee"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_call_tuple_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_spirv_emit::lower_module(&tuple_module(), 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_tuple") else {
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
    let k = vulkane_spirv_emit::lower_module(&struct_module(), 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_struct") else {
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
    let k = vulkane_spirv_emit::lower_module(&m, 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_arrays") else {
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
    let k = vulkane_spirv_emit::lower_module(&m, 0).expect("lowers");
    let words = words(&k);
    let Some(gpu) = gpu::Gpu::open("spirv_module_array_atomic") else {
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
    match vulkane_spirv_emit::lower_module(&m, 0) {
        Err(unpopped::backend::LowerError::UnsupportedKernel { detail }) => assert!(
            detail.contains("ExternCall of `fast_inc`")
                && detail.contains("symbol `__nv_inc` of `libdevice`"),
            "{detail}"
        ),
        other => panic!("wanted a typed refusal, got {other:?}"),
    }
}
