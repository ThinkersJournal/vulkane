// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8d, 64-bit integer atomics through GLSL (`GL_EXT_shader_atomic_int64`): the kernel of
//! `vulkane-test-support::atomic_wide_kernel` (1024 contended updates, each crossing the 32-bit
//! boundary), compiled by `glslangValidator` and run on a device with `shaderInt64` and
//! `shaderBufferInt64Atomics`; without them the test prints a `SKIP (unsupported)` line naming them.
//! The plain load/add/store control is reported, not asserted.

use vulkane_test_support::atomic_wide_kernel;
use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;

use atomic_wide_kernel::{B, BLOCKS, SENTINEL, THREADS, atomic_wide_kernel};
use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{I64, U64};
use vulkane::safe::DeviceFeatures;
use vulkane_glsl_emit::Glsl;

const EXTENSION: &str = "GL_EXT_shader_atomic_int64";

fn run(gpu: &gpu::Gpu, racy: bool) -> Option<Vec<u64>> {
    let g = Glsl
        .lower_kernel(&atomic_wide_kernel(I64, racy))
        .expect("GLSL lowers the 64-bit atomic kernel");
    let words = glslang_words(&g)?;
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let got = gpu.run_grid("main", &words, 8, [BLOCKS, 1, 1]);
    Some(
        got.chunks(2)
            .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
            .collect(),
    )
}

#[test]
fn contended_64_bit_atomics_are_exact_on_a_device_through_glsl() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int64()
        .with_shader_buffer_int64_atomics();
    let Some(gpu) = gpu::Gpu::open_with(
        "glsl_kernel_atomic64",
        Some((&features, "shaderInt64 + shaderBufferInt64Atomics")),
    ) else {
        return; // skip already declared
    };
    let Some(got) = run(&gpu, false) else {
        return;
    };
    let adds = u64::from(THREADS) * (B as u64 + 1);
    assert_eq!(
        got[0],
        SENTINEL.wrapping_add(adds),
        "lost or 32-bit updates"
    );
    assert_eq!(
        got[1],
        1023 + (1 << 40),
        "signed maximum of the shifted ids"
    );
    assert!(got[2] > (1 << 33), "cas winner wrote {:#x}", got[2]);
    assert_eq!(
        got[3],
        SENTINEL.wrapping_add(1),
        "exactly one compare-exchange winner"
    );
    if let Some(racy) = run(&gpu, true) {
        eprintln!(
            "glsl kernel_atomic64 control: a plain 64-bit add left cell 0 at {:#x} of {:#x}",
            racy[0].wrapping_sub(SENTINEL),
            adds
        );
    }
}

/// Both 64-bit dtypes declare the extension and compile; a 64-bit kernel with no atomic (the racy
/// kernel still has others, so the control is a plain store) does not declare it.
#[test]
fn the_extension_is_declared_only_for_a_wide_kernel_with_an_atomic() {
    for ty in [I64, U64] {
        let g = Glsl
            .lower_kernel(&atomic_wide_kernel(ty, false))
            .expect("lowers");
        for needle in [EXTENSION, "atomicAdd", "atomicMax", "atomicCompSwap"] {
            assert!(
                g.source.contains(needle),
                "wanted `{needle}` in\n{}",
                g.source
            );
        }
        let _ = glslang_words(&g);
    }
    let mut plain = atomic_wide_kernel(I64, true);
    plain.body.0.truncate(3); // the `Let`, the `Load` and the `Store`
    let g = Glsl.lower_kernel(&plain).expect("lowers");
    assert!(g.source.contains("int64_t"), "{}", g.source);
    assert!(!g.source.contains(EXTENSION), "{}", g.source);
}

/// An atomic only inside an `If` still declares the extension (the scan descends).
#[test]
fn a_nested_atomic_declares_the_extension() {
    use unpopped::ir::ScalarExpr as E;
    use unpopped::kernel::{Block, Stmt};
    let mut k = atomic_wide_kernel(I64, false);
    let body = std::mem::take(&mut k.body.0);
    k.body.0 = vec![
        body[0].clone(),
        Stmt::If {
            cond: E::ConstInt(1, I64),
            then: Block(vec![body[1].clone()]),
            els: Block(vec![]),
        },
    ];
    let g = Glsl.lower_kernel(&k).expect("lowers");
    assert!(g.source.contains(EXTENSION), "{}", g.source);
    let _ = glslang_words(&g);
}

#[test]
fn shared_64_bit_atomics_are_exact_on_a_device_through_glsl() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int64()
        .with_shader_shared_int64_atomics();
    let Some(gpu) = gpu::Gpu::open_with(
        "glsl_kernel_shared_atomic64",
        Some((&features, "shaderInt64 + shaderSharedInt64Atomics")),
    ) else {
        return; // skip already declared
    };
    use vulkane_test_support::atomic_shared_wide_kernel;
    let g = Glsl
        .lower_kernel(&atomic_shared_wide_kernel::atomic_shared_wide_kernel(I64))
        .expect("lowers");
    assert!(g.source.contains(EXTENSION), "{}", g.source);
    let Some(words) = glslang_words(&g) else {
        return;
    };
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    let cells = atomic_shared_wide_kernel::expected().len() * 2;
    let got = gpu.run_grid(
        "main",
        &words,
        cells,
        [atomic_shared_wide_kernel::BLOCKS, 1, 1],
    );
    let got: Vec<u64> = got
        .chunks(2)
        .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
        .collect();
    assert_eq!(got, atomic_shared_wide_kernel::expected());
}
