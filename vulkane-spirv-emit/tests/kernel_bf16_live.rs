// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Bf16` as a compute dtype on a live device (`vulkane_test_support::bf16_kernel`): each operation rounds to bfloat16
//! (a multiply feeding an add must not fuse), subnormals survive (`DenormPreserve` at 32 bits, where the arithmetic
//! runs), and NaN, infinities and signed zeros come out as IEEE gives them. Each case proves its mutant differs from the
//! expected output. A device without `storageBuffer16BitAccess` + `shaderInt16`, or without the 32-bit float controls
//! the module declares, prints a `SKIP (unsupported)` line naming it.

use vulkane_test_support::bf16_kernel;
use vulkane_test_support::common;
use vulkane_test_support::float_kernel;
use vulkane_test_support::gpu;

use bf16_kernel::{bf16_decode, bf16_round, data, data_subnormal, same};
use float_kernel::{Case, float_kernel};
use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::Bf16;
use vulkane::safe::DeviceFeatures;
use vulkane_spirv_emit::{SpirV, required_features};

fn run(tag: &str, case: Case, a: &[u32], b: &[u32]) -> Option<Vec<u32>> {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int16()
        .with_storage_buffer16_bit_access();
    let gpu = gpu::Gpu::open_with(
        tag,
        Some((&features, "shaderInt16 + storageBuffer16BitAccess")),
    )?;
    let g = SpirV
        .lower_kernel(&float_kernel(Bf16, case))
        .expect("the SPIR-V backend lowers the Bf16 kernel");
    let words = g.words().expect("words").to_vec();
    let need = required_features(&words).expect("a module");
    let fc = gpu.float_controls();
    eprintln!("Bf16 kernel needs {need:?}; device float controls: {fc:?}");
    if !fc.is_some_and(|c| c.denorm_preserve_f32 && c.signed_zero_inf_nan_preserve_f32) {
        common::skip(common::Missing::capability(
            "DenormPreserve + SignedZeroInfNanPreserve at 32 bits (VkPhysicalDeviceFloatControlsProperties)",
        ));
        return None;
    }
    Some(gpu.run(&g.name, &words, &[a, b]))
}

fn check(tag: &str, case: Case) {
    let (a, b, want, mutant) = data(case);
    assert!(
        same(&mutant, &want).is_err(),
        "{case:?}: the mutant is indistinguishable, so the case proves nothing"
    );
    let Some(got) = run(tag, case, &a, &b) else {
        return; // skip already declared
    };
    same(&got, &want).unwrap_or_else(|e| panic!("Bf16 {case:?}: {e}"));
}

#[test]
fn bf16_mul_add_rounds_each_step_and_is_unfused_on_a_device() {
    check("spirv_bf16_muladd", Case::MulAdd);
}

#[test]
fn bf16_max_min_floor_match_ieee_on_a_device() {
    check("spirv_bf16_max", Case::Max);
    check("spirv_bf16_min", Case::Min);
    check("spirv_bf16_floor", Case::Floor);
}

#[test]
fn bf16_subnormals_are_kept_on_a_device() {
    let (a, b, exact, flushed) = data_subnormal();
    assert!(same(&flushed, &exact).is_err(), "flushing must be visible");
    let Some(got) = run("spirv_bf16_subnormal", Case::MulAdd, &a, &b) else {
        return;
    };
    same(&got, &exact).unwrap_or_else(|e| panic!("Bf16 subnormals: {e}"));
}

/// 256 multiply-adds over dense significands: a lowering that skipped the rounding (the store then truncates) or
/// rounded only at the end gives another answer somewhere, which the shared pairs above do not show for truncation.
#[test]
fn bf16_rounds_to_nearest_even_after_each_step_on_a_device() {
    let (mut a, mut b, mut want) = (vec![], vec![], vec![]);
    let (mut truncated, mut once) = (vec![], vec![]);
    for k in 0..256u16 {
        let x = bf16_decode(0x3f80 + k % 128);
        let y = bf16_decode(0x3f80 + (k * 37 + 11) % 128);
        let (hx, hy) = (bf16_round(x), bf16_round(y));
        a.push(hx);
        b.push(hy);
        want.push(bf16_round(bf16_decode(bf16_round(x * y)) + x));
        truncated.push((((x * y + x) as f32).to_bits() >> 16) as u16);
        once.push(bf16_round(x * y + x));
    }
    let pack = |h: &[u16]| -> Vec<u32> {
        h.chunks(2)
            .map(|c| u32::from(c[0]) | (u32::from(c[1]) << 16))
            .collect()
    };
    let want = pack(&want);
    assert!(same(&pack(&truncated), &want).is_err(), "truncation shows");
    assert!(same(&pack(&once), &want).is_err(), "one rounding shows");
    let Some(got) = run("spirv_bf16_rounding", Case::MulAdd, &pack(&a), &pack(&b)) else {
        return;
    };
    same(&got, &want).unwrap_or_else(|e| panic!("Bf16 rounding: {e}"));
}
