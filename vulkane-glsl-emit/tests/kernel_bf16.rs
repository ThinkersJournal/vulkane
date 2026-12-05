// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Bf16` kernels through GLSL (ROADMAP 8e): compiled by `glslangValidator` and run on a device against the host oracle
//! of `vulkane_test_support::bf16_kernel`. A device without `storageBuffer16BitAccess` + `shaderInt16`, or without
//! `shaderDenormPreserveFloat32`, prints a `SKIP (unsupported)` line. `VULKANE_DEVICE_NAME` selects the adapter.

use vulkane_test_support::bf16_kernel::{bf16_decode, bf16_round, data, data_subnormal, same};
use vulkane_test_support::float_kernel::{Case, THREADS, float_kernel};
use vulkane_test_support::glslang::{glslang_words, validates};
use vulkane_test_support::{common, gpu};

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::Bf16;
use vulkane::safe::DeviceFeatures;
use vulkane_glsl_emit::Glsl;

/// `a` and `b` through the kernel of `case`, or `None` after a declared skip.
fn run(tag: &str, case: Case, a: &[u32], b: &[u32]) -> Option<Vec<u32>> {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int16()
        .with_storage_buffer16_bit_access();
    let gpu = gpu::Gpu::open_with(
        tag,
        Some((&features, "shaderInt16 + storageBuffer16BitAccess")),
    )?;
    if !gpu
        .float_controls()
        .is_some_and(|c| c.denorm_preserve_f32 && c.signed_zero_inf_nan_preserve_f32)
    {
        common::skip(common::Missing::capability(
            "DenormPreserve + SignedZeroInfNanPreserve at 32 bits (VkPhysicalDeviceFloatControlsProperties)",
        ));
        return None;
    }
    let g = Glsl
        .lower_kernel(&float_kernel(Bf16, case))
        .expect("GLSL lowers the Bf16 kernel");
    let words = glslang_words(&g)?;
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
    // The kernel is one block of `THREADS`; two bfloat16 values share a word.
    assert_eq!(a.len() * 2, THREADS as usize);
    Some(gpu.run("main", &words, &[a, b]))
}

fn check(tag: &str, case: Case) {
    let (a, b, want, mutant) = data(case);
    assert!(same(&mutant, &want).is_err(), "{case:?} proves nothing");
    let Some(got) = run(tag, case, &a, &b) else {
        return;
    };
    same(&got, &want).unwrap_or_else(|e| panic!("Bf16 {case:?}: {e}"));
}

#[test]
fn bf16_ops_match_the_oracle_on_a_device_through_glsl() {
    check("glsl_bf16_muladd", Case::MulAdd);
    check("glsl_bf16_max", Case::Max);
    check("glsl_bf16_min", Case::Min);
    check("glsl_bf16_floor", Case::Floor);
}

#[test]
fn bf16_subnormals_are_kept_on_a_device_through_glsl() {
    let (a, b, exact, flushed) = data_subnormal();
    assert!(same(&flushed, &exact).is_err(), "flushing must be visible");
    let Some(got) = run("glsl_bf16_subnormal", Case::MulAdd, &a, &b) else {
        return;
    };
    same(&got, &exact).unwrap_or_else(|e| panic!("Bf16 subnormals: {e}"));
}

/// Dense significands: skipping the rounding (the store truncates) or rounding once at the end differs somewhere.
#[test]
fn bf16_rounds_to_nearest_even_after_each_step_on_a_device_through_glsl() {
    let (mut a, mut b, mut want, mut truncated) = (vec![], vec![], vec![], vec![]);
    for k in 0..256u16 {
        let x = bf16_decode(0x3f80 + k % 128);
        let y = bf16_decode(0x3f80 + (k * 37 + 11) % 128);
        a.push(bf16_round(x));
        b.push(bf16_round(y));
        want.push(bf16_round(bf16_decode(bf16_round(x * y)) + x));
        truncated.push((((x * y + x) as f32).to_bits() >> 16) as u16);
    }
    let pack = |h: &[u16]| -> Vec<u32> {
        h.chunks(2)
            .map(|c| u32::from(c[0]) | (u32::from(c[1]) << 16))
            .collect()
    };
    let want = pack(&want);
    assert!(same(&pack(&truncated), &want).is_err(), "truncation shows");
    let Some(got) = run("glsl_bf16_rounding", Case::MulAdd, &pack(&a), &pack(&b)) else {
        return;
    };
    same(&got, &want).unwrap_or_else(|e| panic!("Bf16 rounding: {e}"));
}
