// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8d, float atomics on a live device: 1024 contended `F32`/`F64` adds and exchanges
//! (`vulkane-test-support::atomic_float_kernel`). The device needs `VK_EXT_shader_atomic_float` with the
//! buffer add feature; one without it prints a `SKIP (unsupported)` line naming it. `VULKANE_DEVICE_NAME`
//! selects the adapter on a machine whose first one lacks it.

use vulkane_test_support::atomic_float_kernel::{BLOCKS, EXCHANGED, THREADS, atomic_float_kernel};
use vulkane_test_support::glslang::validates;
use vulkane_test_support::{common, gpu};

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{self, F16, F32, F64};
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_spirv_emit::{SpirV, required_features};

fn lowered(ty: ElementKind) -> (String, Vec<u32>) {
    let g = SpirV
        .lower_kernel(&atomic_float_kernel(ty))
        .expect("the SPIR-V backend lowers the float atomic kernel");
    let words = g.words().expect("words").to_vec();
    if let Some((ok, err)) = validates(&words) {
        assert!(
            ok,
            "spirv-val rejected the module:
{err}
{}",
            g.source
        );
    }
    (g.name.clone(), words)
}

fn run(ty: ElementKind, features: DeviceFeatures, tag: &str, label: &str) {
    common::require_serialization_lock();
    let extensions = DeviceExtensions::new().ext_shader_atomic_float();
    let Some(gpu) =
        gpu::Gpu::open_with_extensions(tag, Some((&features, label)), Some(&extensions))
    else {
        return; // skip already declared
    };
    let (name, words) = lowered(ty);
    let wide = ty == F64;
    let got = gpu.run_grid(&name, &words, if wide { 4 } else { 2 }, [BLOCKS, 1, 1]);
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
fn contended_f32_atomics_are_exact_on_a_device() {
    let features = DeviceFeatures::new().with_shader_buffer_float32_atomic_add();
    let features = features.with_shader_buffer_float32_atomics();
    run(
        F32,
        features,
        "spirv_atomic_f32",
        "shaderBufferFloat32AtomicAdd",
    );
}

#[test]
fn contended_f64_atomics_are_exact_on_a_device() {
    let features = DeviceFeatures::new()
        .with_shader_float64()
        .with_shader_buffer_float64_atomic_add()
        .with_shader_buffer_float64_atomics();
    run(
        F64,
        features,
        "spirv_atomic_f64",
        "shaderBufferFloat64AtomicAdd",
    );
}

/// The module names the capability the host must enable, one per width; `F16` is declined by name.
#[test]
fn the_capability_follows_the_width_and_f16_is_declined() {
    for (ty, f32_add, f64_add) in [(F32, true, false), (F64, false, true)] {
        let need = required_features(&lowered(ty).1).expect("a module");
        assert_eq!(
            (need.atomic_float32_add, need.atomic_float64_add),
            (f32_add, f64_add),
            "{need:?}"
        );
    }
    let err = SpirV
        .lower_kernel(&atomic_float_kernel(F16))
        .expect_err("declined");
    assert!(format!("{err:?}").to_lowercase().contains("f16"), "{err:?}");
}
