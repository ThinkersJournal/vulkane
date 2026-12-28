// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped's shared `Backend::lower_kernel` corpus (`unpopped::launch_cases`) through WGSL: each case is compiled with
//! `naga`, run on a device and compared with the launch interpreter's result, byte for byte.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE`.

use unpopped::backend::{Backend, GeneratedKernel};
use unpopped::launch_cases::{LaunchCase, launch_cases};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_vocab::ElementKind;
use vulkane_test_support::{common, gpu};
use vulkane_wgsl_emit::Wgsl;

/// Float kernels: WGSL cannot be held to the oracle's rounding.
const DECLINED: [&str; 9] = [
    "fma_shape_f32",
    "div_f32",
    "launch_subgroup_range_f32",
    "f16_add",
    "bf16_add",
    "f16_fma",
    "bf16_fma",
    "u4_copy",
    "i4_copy",
];

/// Narrow-float and packed-integer kernels (unpopped 0.166 corpus): the compute dtype is one lane type, so a F16/Bf16
/// operand, a packed U4/I4 buffer and a scalar parameter in a narrow kernel are refused by name, not lowered.
const NARROW: [&str; 6] = [
    "f16_add", "bf16_add", "f16_fma", "bf16_fma", "u4_copy", "i4_copy",
];

/// The reasons a narrow-dtype case is declined by name.
fn narrow_reason(msg: &str) -> bool {
    [
        "compute dtype",
        "scalar parameter is not lowered",
        "float-control",
    ]
    .iter()
    .any(|r| msg.contains(r))
}

/// `naga`'s SPIR-V for `source`; a parse or validation failure is a test failure.
fn naga_words(name: &str, source: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{name}: {}\n{source}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}\n{source}"));
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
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
        let near = data.len() == want.len()
            && data
                .iter()
                .zip(&want)
                .all(|(&g, &w)| u64::from(g.abs_diff(w)) <= case.ulps);
        assert!(
            near,
            "{}: buffer {i}: {data:?} != {want:?}\n{}",
            case.name, k.source
        );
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
        if let Err(e) = Wgsl.lower_kernel(&case.kernel) {
            let msg = e.to_string();
            let right_reason = if NARROW.contains(&case.name.as_str()) {
                narrow_reason(&msg)
            } else {
                msg.contains("a F32 kernel is not lowered")
            };
            assert!(right_reason, "{}: {e}", case.name);
            declined.push(case.name);
        }
    }
    assert_eq!(declined, DECLINED);
}

#[test]
fn the_corpus_matches_the_oracle_on_a_device() {
    common::require_serialization_lock();
    let Some(gpu) = gpu::Gpu::open_with("wgsl_launch_corpus", None) else {
        return; // skip already declared
    };
    let mut ran = 0;
    for case in launch_cases() {
        if DECLINED.contains(&case.name.as_str()) {
            continue;
        }
        let k = Wgsl.lower_kernel(&case.kernel).expect(&case.name);
        let words = naga_words(&case.name, &k.source);
        check(&gpu, &k, &words, &case);
        ran += 1;
    }
    assert_eq!(ran, launch_cases().len() - DECLINED.len());
    assert!(ran > 0);
    eprintln!(
        "wgsl launch corpus: {ran} cases matched on {}",
        gpu.identity()
    );
}
