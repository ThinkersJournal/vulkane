// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8d, float atomics through GLSL (`GL_EXT_shader_atomic_float`): the kernel of
//! `vulkane-test-support::atomic_float_kernel` (1024 contended adds and exchanges), compiled by
//! `glslangValidator` and run on a device with `VK_EXT_shader_atomic_float` and the buffer add
//! feature; one without it prints a `SKIP (unsupported)` line naming it. `VULKANE_DEVICE_NAME`
//! selects the adapter on a machine whose first one lacks it.

use vulkane_test_support::atomic_float_kernel::{BLOCKS, EXCHANGED, THREADS, atomic_float_kernel};
use vulkane_test_support::glslang::{glslang_words, validates};
use vulkane_test_support::{common, gpu};

use unpopped::backend::Backend;
use unpopped::kernel::{AtomicOp, Stmt};
use unpopped_vocab::ElementKind::{self, F16, F32, F64};
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_glsl_emit::Glsl;

const EXTENSION: &str = "GL_EXT_shader_atomic_float";

fn run(ty: ElementKind, features: DeviceFeatures, tag: &str, label: &str) {
    common::require_serialization_lock();
    let extensions = DeviceExtensions::new().ext_shader_atomic_float();
    let Some(gpu) =
        gpu::Gpu::open_with_extensions(tag, Some((&features, label)), Some(&extensions))
    else {
        return; // skip already declared
    };
    let g = Glsl
        .lower_kernel(&atomic_float_kernel(ty))
        .expect("GLSL lowers the float atomic kernel");
    let Some(words) = glslang_words(&g) else {
        return;
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let wide = ty == F64;
    let got = gpu.run_grid("main", &words, if wide { 4 } else { 2 }, [BLOCKS, 1, 1]);
    let values: Vec<f64> = if wide {
        got.chunks(2)
            .map(|w| f64::from_bits(u64::from(w[0]) | (u64::from(w[1]) << 32)))
            .collect()
    } else {
        got.iter().map(|&w| f64::from(f32::from_bits(w))).collect()
    };
    assert_eq!(
        values,
        [f64::from(THREADS), EXCHANGED],
        "{}",
        gpu.identity()
    );
    eprintln!("{tag}: exact on {}", gpu.identity());
}

#[test]
fn contended_f32_atomics_are_exact_on_a_device_through_glsl() {
    let features = DeviceFeatures::new().with_shader_buffer_float32_atomic_add();
    let features = features.with_shader_buffer_float32_atomics();
    run(
        F32,
        features,
        "glsl_atomic_f32",
        "shaderBufferFloat32AtomicAdd",
    );
}

#[test]
fn contended_f64_atomics_are_exact_on_a_device_through_glsl() {
    let features = DeviceFeatures::new()
        .with_shader_float64()
        .with_shader_buffer_float64_atomic_add()
        .with_shader_buffer_float64_atomics();
    run(
        F64,
        features,
        "glsl_atomic_f64",
        "shaderBufferFloat64AtomicAdd",
    );
}

#[test]
fn the_extension_is_declared_and_the_rest_stays_declined() {
    for ty in [F32, F64] {
        let g = Glsl.lower_kernel(&atomic_float_kernel(ty)).expect("lowers");
        for needle in [EXTENSION, "atomicAdd(", "atomicExchange("] {
            assert!(
                g.source.contains(needle),
                "wanted `{needle}` in\n{}",
                g.source
            );
        }
        let _ = glslang_words(&g);
        for op in [AtomicOp::Min, AtomicOp::Max, AtomicOp::Xor] {
            let mut k = atomic_float_kernel(ty);
            let Stmt::AtomicRmw { op: first, .. } = &mut k.body.0[0] else {
                panic!("the kernel starts with an atomic");
            };
            *first = op;
            assert!(Glsl.lower_kernel(&k).is_err(), "{ty:?} {op:?} lowered");
        }
    }
    assert!(Glsl.lower_kernel(&atomic_float_kernel(F16)).is_err());
}

fn run_shared(ty: ElementKind, features: DeviceFeatures, tag: &str, label: &str) {
    use vulkane_test_support::atomic_shared_float_kernel as shared;
    common::require_serialization_lock();
    let extensions = DeviceExtensions::new().ext_shader_atomic_float();
    let Some(gpu) =
        gpu::Gpu::open_with_extensions(tag, Some((&features, label)), Some(&extensions))
    else {
        return; // skip already declared
    };
    let g = Glsl
        .lower_kernel(&shared::atomic_shared_float_kernel(ty))
        .expect("lowers");
    let Some(words) = glslang_words(&g) else {
        return;
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let wide = ty == F64;
    let cells = shared::expected().len() * if wide { 2 } else { 1 };
    let got = gpu.run_grid("main", &words, cells, [shared::BLOCKS, 1, 1]);
    let values: Vec<f64> = if wide {
        got.chunks(2)
            .map(|w| f64::from_bits(u64::from(w[0]) | (u64::from(w[1]) << 32)))
            .collect()
    } else {
        got.iter().map(|&w| f64::from(f32::from_bits(w))).collect()
    };
    assert_eq!(values, shared::expected(), "{}", gpu.identity());
    eprintln!("{tag}: exact on {}", gpu.identity());
}

#[test]
fn shared_f32_atomics_are_exact_on_a_device_through_glsl() {
    let features = DeviceFeatures::new().with_shader_shared_float32_atomic_add();
    let features = features
        .with_shader_shared_float32_atomics()
        .with_shader_buffer_float32_atomics();
    run_shared(
        F32,
        features,
        "glsl_shared_atomic_f32",
        "shaderSharedFloat32AtomicAdd",
    );
}

#[test]
fn shared_f64_atomics_are_exact_on_a_device_through_glsl() {
    let features = DeviceFeatures::new()
        .with_shader_float64()
        .with_shader_shared_float64_atomic_add()
        .with_shader_shared_float64_atomics()
        .with_shader_buffer_float64_atomics();
    run_shared(
        F64,
        features,
        "glsl_shared_atomic_f64",
        "shaderSharedFloat64AtomicAdd",
    );
}
