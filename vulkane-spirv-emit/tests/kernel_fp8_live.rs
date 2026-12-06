// SPDX-License-Identifier: MIT OR Apache-2.0
//! FP8 conversions on a live device (`vulkane_test_support::fp8_kernel`) against `unpopped`'s oracle, bit for bit:
//! all 256 codes of `Fp8E4M3FN` and `Fp8E5M2` to `F32`, and `F32` to each over every rounding boundary, with `Wrap`
//! and `ClampFinite`. A `NaN` decodes to some `NaN` of the same sign. A device without `shaderInt8` +
//! `storageBuffer8BitAccess` prints a `SKIP (unsupported)` line naming it.

use vulkane_test_support::common;
use vulkane_test_support::fp8_kernel::{THREADS, convert, encode_inputs, oracle};
use vulkane_test_support::gpu;

use unpopped::backend::Backend;
use unpopped::ir::{RoundMode, Saturation};
use unpopped::kernel::KernelFn;
use unpopped_vocab::ElementKind::{self, F32, Fp8E4M3FN, Fp8E5M2};
use vulkane::safe::DeviceFeatures;
use vulkane_spirv_emit::SpirV;

fn open(tag: &str) -> Option<gpu::Gpu> {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int8()
        .with_storage_buffer8_bit_access();
    gpu::Gpu::open_with(
        tag,
        Some((&features, "shaderInt8 + storageBuffer8BitAccess")),
    )
}

/// The device's output words for one batch; the input buffer is `THREADS` words, which is also the output's size.
fn run(gpu: &gpu::Gpu, kernel: &KernelFn, input: &[u8]) -> Vec<u8> {
    let g = SpirV.lower_kernel(kernel).expect("lowers");
    let mut words: Vec<u32> = input
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect();
    words.resize(THREADS, 0);
    gpu.run(&g.name, g.words().expect("words"), &[&words])
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

#[test]
fn every_fp8_code_decodes_to_the_oracles_value_on_a_device() {
    let Some(gpu) = open("spirv_fp8_decode") else {
        return; // skip already declared
    };
    let codes: Vec<u8> = (0..=255u8).collect();
    for from in [Fp8E4M3FN, Fp8E5M2] {
        let k = convert(from, F32, RoundMode::NearestEven, Saturation::Wrap);
        let want = oracle(&k, from, F32, &codes);
        let got = run(&gpu, &k, &codes);
        for (code, (g, w)) in got.chunks_exact(4).zip(want.chunks_exact(4)).enumerate() {
            let g = f32::from_le_bytes(g.try_into().expect("four bytes"));
            let w = f32::from_le_bytes(w.try_into().expect("four bytes"));
            let same = if w.is_nan() {
                g.is_nan() && g.is_sign_negative() == w.is_sign_negative()
            } else {
                g.to_bits() == w.to_bits()
            };
            assert!(
                same,
                "{from:?} code {code:#04x}: device {g:e}, oracle {w:e}"
            );
        }
    }
}

fn check_encode(gpu: &gpu::Gpu, to: ElementKind, sat: Saturation) {
    let k = convert(F32, to, RoundMode::NearestEven, sat);
    let truncating = convert(F32, to, RoundMode::TowardZero, sat);
    let mut differs_from_truncation = false;
    for batch in encode_inputs(to).chunks_exact(THREADS) {
        let input: Vec<u8> = batch.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want = oracle(&k, F32, to, &input);
        differs_from_truncation |= oracle(&truncating, F32, to, &input) != want;
        let got = run(gpu, &k, &input);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g,
                w,
                "{to:?} {sat:?} of {:e} ({:#010x}): device {g:#04x}, oracle {w:#04x}",
                batch[i],
                batch[i].to_bits()
            );
        }
    }
    assert!(
        differs_from_truncation,
        "the inputs cannot tell rounding from truncation"
    );
}

#[test]
fn f32_encodes_to_the_oracles_fp8_code_on_a_device() {
    let Some(gpu) = open("spirv_fp8_encode") else {
        return; // skip already declared
    };
    for to in [Fp8E4M3FN, Fp8E5M2] {
        for sat in [Saturation::Wrap, Saturation::ClampFinite] {
            check_encode(&gpu, to, sat);
        }
    }
}
