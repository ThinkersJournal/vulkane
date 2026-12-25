// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped's shared `Backend::lower_kernel` corpus (`unpopped::launch_cases`) through HLSL: each
//! case the backend lowers is compiled by `dxc`, run on a device and compared byte for byte with the
//! launch interpreter's result. Every case it does not lower is a decline pinned by name, so a case
//! added upstream or a changed refusal fails here instead of passing unseen.
//!
//! Without a device or `dxc` the test follows `VULKANE_REQUIRE_DEVICE` and `VULKANE_REQUIRE_DXC`.

use std::process::Command;

use unpopped::backend::{Backend, GeneratedKernel};
use unpopped::launch_cases::{LaunchCase, launch_cases};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_vocab::ElementKind;
use vulkane::safe::DeviceFeatures;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::{common, gpu};

/// The `F32` cases, declined because HLSL cannot request `SignedZeroInfNanPreserve`.
/// `params_block_i32`: a struct parameter (unpopped `ParamKind::Struct`) is not lowered by any emitter here yet.
const DECLINED: [&str; 8] = [
    "fma_shape_f32",
    "div_f32",
    "launch_subgroup_range_f32",
    "params_block_i32",
    "f16_add",
    "bf16_add",
    "f16_fma",
    "bf16_fma",
];

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn dxc_words(k: &GeneratedKernel) -> Option<Vec<u32>> {
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.hlsl"), dir.path().join("k.spv"));
    std::fs::write(&src, &k.source).unwrap();
    let out = Command::new("dxc")
        .args(["-T", "cs_6_2", "-E", &k.name, "-spirv"])
        .arg("-fspv-target-env=vulkan1.1")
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
        "dxc failed:\n{}\n--- source ---\n{}",
        String::from_utf8_lossy(&out.stderr),
        k.source
    );
    Some(words_of(&std::fs::read(&spv).unwrap()))
}

/// The params block of `case`: `b<i>_stride<d>` and `b<i>_base` from argument `i`'s view, `p<i>` the
/// scalar argument `i`. A field of any other shape fails.
fn params_bytes(k: &GeneratedKernel, case: &LaunchCase) -> Vec<u8> {
    let block = k
        .interface()
        .as_ref()
        .and_then(|i| i.params_block.as_ref())
        .expect("a params block");
    let mut bytes = vec![0u8; usize::try_from(block.size).unwrap()];
    for f in &block.fields {
        let at = usize::try_from(f.offset).unwrap();
        if let Some(p) = f.name.strip_prefix('p') {
            // `p<i>` is the scalar argument `i`; `p<i>_<k>` is field `k` of the struct argument `i`.
            let (i, k) = p.split_once('_').map_or((p, None), |(i, k)| (i, Some(k)));
            let v = match (&case.args[i.parse::<usize>().unwrap()], k) {
                (KernelArg::Int(v), None) => *v,
                (KernelArg::Struct(fs), Some(k)) => match fs[k.parse::<usize>().unwrap()] {
                    KernelArg::Int(v) => v,
                    _ => panic!("{}: {} is not an integer field", case.name, f.name),
                },
                _ => panic!("{}: {} is not an integer argument", case.name, f.name),
            };
            assert_eq!(f.ty, ElementKind::I32, "{}", f.name);
            bytes[at..at + 4].copy_from_slice(&i32::try_from(v).unwrap().to_le_bytes());
            continue;
        }
        let (i, field) = f.name[1..].split_once('_').expect("b<i>_<field>");
        let KernelArg::Buffer(b) = &case.args[i.parse::<usize>().unwrap()] else {
            panic!("{}: {} is not a buffer argument", case.name, f.name)
        };
        let v = match field.strip_prefix("stride") {
            Some(d) => b.strides[d.parse::<usize>().unwrap()],
            None => {
                assert_eq!(field, "base", "{}", f.name);
                b.base_offset
            }
        };
        assert_eq!(f.ty, ElementKind::I64, "{}", f.name);
        bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Run `case` and compare every buffer: a written one with the oracle's bytes, any other unchanged,
/// and the guard words past each buffer's data still the sentinel.
fn check(gpu: &gpu::Gpu, k: &GeneratedKernel, words: &[u32], case: &LaunchCase) {
    let buffers: Vec<Vec<u32>> = case
        .args
        .iter()
        .filter_map(|a| match a {
            KernelArg::Buffer(b) => Some(words_of(&b.bytes)),
            _ => None,
        })
        .collect();
    let launch = case.kernel.launch.as_ref().expect("a launched kernel");
    let params = params_bytes(k, case);
    let got = gpu.run_buffers(&k.name, words, &buffers, launch.grid, &params);
    for (i, (after, before)) in got.iter().zip(&buffers).enumerate() {
        let want = case
            .expected
            .iter()
            .find(|(p, _)| *p == i)
            .map_or_else(|| before.clone(), |(_, b)| words_of(&b.bytes));
        let (data, guard) = after.split_at(want.len());
        assert_eq!(data, want, "{}: buffer {i}\n{}", case.name, k.source);
        assert!(
            guard.iter().all(|&w| w == gpu::SENTINEL),
            "{}: buffer {i} was written past its end",
            case.name
        );
    }
}

#[test]
fn every_case_is_lowered_or_is_a_named_decline() {
    let mut declined = Vec::new();
    for case in launch_cases() {
        // A lowered case is compared bit for bit, so it must be one the corpus holds at 0 ulps.
        assert!(
            case.ulps == 0 || DECLINED.contains(&case.name.as_str()),
            "{}",
            case.name
        );
        if let Err(e) = Hlsl.lower_kernel(&case.kernel) {
            assert!(
                (case.name == "params_block_i32" && e.to_string().contains("param"))
                    || e.to_string().contains("SignedZeroInfNanPreserve"),
                "{}: {e}",
                case.name
            );
            declined.push(case.name);
        }
    }
    assert_eq!(declined, DECLINED);
}

#[test]
fn the_lowered_corpus_matches_the_oracle_on_a_device() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new().with_shader_int64();
    let Some(gpu) = gpu::Gpu::open_with("hlsl_launch_corpus", Some((&features, "shaderInt64")))
    else {
        return; // skip already declared
    };
    let mut ran = 0;
    for case in launch_cases() {
        if DECLINED.contains(&case.name.as_str()) {
            continue;
        }
        let k = Hlsl.lower_kernel(&case.kernel).expect(&case.name);
        let Some(words) = dxc_words(&k) else {
            return; // no dxc, declared above
        };
        check(&gpu, &k, &words, &case);
        ran += 1;
    }
    assert_eq!(ran, launch_cases().len() - DECLINED.len());
    assert!(ran > 0);
    eprintln!(
        "hlsl launch corpus: {ran} cases matched on {}",
        gpu.identity()
    );
}
