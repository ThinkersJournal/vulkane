// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed values (`vec2`, `vec4`) in an `F32` kernel on a live device (`tests/support/vector_kernel.rs`):
//! `Pack`, lane-wise `Add`/`Mul`/`Max` and `Extract`, with a lane swap that reads the lanes it
//! overwrites. One run per lane, each bit-exact against native `f32` (NaN equal to NaN). The mutants
//! (fused, no swap, swap in place) each differ from the reference somewhere. A device without the float
//! controls prints a `SKIP (unsupported)` line naming the capability.

use vulkane_test_support::common;
use vulkane_test_support::glslang::validates;
use vulkane_test_support::gpu;
use vulkane_test_support::vector_kernel;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{self, F16, F64};
use unpopped_vocab::ElementKind::{I32, U32};
use vector_kernel::{
    Variant, data, int_data, int_vector_kernel, minmax_data, minmax_kernel, same, vector_kernel,
    wide_float_data, wide_float_kernel, wide_float_same,
};
use vulkane::safe::DeviceFeatures;
use vulkane_spirv_emit::SpirV;

fn run(tag: &str, lanes: u8, store: u8) -> Option<Vec<u32>> {
    common::require_serialization_lock();
    let gpu = gpu::Gpu::open(tag)?;
    let g = SpirV
        .lower_kernel(&vector_kernel(lanes, store))
        .expect("the SPIR-V backend lowers the vector kernel");
    if !gpu
        .float_controls()
        .is_some_and(|c| c.denorm_preserve_f32 && c.signed_zero_inf_nan_preserve_f32)
    {
        common::skip(common::Missing::capability(
            "DenormPreserve + SignedZeroInfNanPreserve at 32 bits (VkPhysicalDeviceFloatControlsProperties)",
        ));
        return None;
    }
    let (a, b, _) = data(lanes, store, Variant::Right);
    Some(gpu.run(&g.name, g.words().expect("words"), &[&a, &b]))
}

#[test]
fn every_lane_of_vec2_vec3_and_vec4_matches_native_f32_on_a_device() {
    for lanes in [2u8, 3, 4] {
        for store in 0..lanes {
            let Some(got) = run(&format!("spirv_vec{lanes}_lane{store}"), lanes, store) else {
                return; // skip already declared
            };
            let (_, _, want) = data(lanes, store, Variant::Right);
            same(&got, &want).unwrap_or_else(|e| panic!("vec{lanes} lane {store}: {e}"));
        }
    }
}

/// Mutants: every wrong kernel differs from the reference in some lane (so the device check above would
/// fail it), and the comparison accepts the reference against itself.
#[test]
fn the_fused_the_unswapped_and_the_in_place_kernels_would_fail_the_check() {
    for (lanes, variants) in [
        (2u8, vec![Variant::Fused, Variant::NoSwap, Variant::InPlace]),
        (3, vec![Variant::NoSwap, Variant::InPlace]),
        (4, vec![Variant::NoSwap, Variant::InPlace]),
    ] {
        for v in variants {
            let differs = (0..lanes).any(|s| {
                let (_, _, wrong) = data(lanes, s, v);
                let (_, _, right) = data(lanes, s, Variant::Right);
                same(&wrong, &right).is_err()
            });
            assert!(differs, "vec{lanes} {v:?} is indistinguishable");
        }
        let (_, _, r) = data(lanes, 0, Variant::Right);
        assert!(same(&r, &r).is_ok());
    }
}

/// The two-lane float kernel keeps a vector, and both its multiply and add are `NoContraction`.
#[test]
fn float_packed_values_are_native_vectors_with_no_contraction() {
    let g = SpirV.lower_kernel(&vector_kernel(2, 0)).expect("lowers");
    let text = &g.source;
    // The multiply's result type is a two-lane vector type.
    let words = |op: &str| -> Vec<&str> {
        let line = text.lines().find(|l| l.contains(op)).unwrap_or_else(|| {
            panic!(
                "{op}:
{text}"
            )
        });
        line.split_whitespace().collect()
    };
    let ty = words("= OpFMul")[3];
    let decl = words(&format!("{ty} = OpTypeVector"));
    assert_eq!(
        decl.last(),
        Some(&"2"),
        "{decl:?}
{text}"
    );
    assert_eq!(text.matches("OpFMul").count(), 1, "{text}");
    assert_eq!(text.matches("OpFAdd").count(), 1, "{text}");
    assert_eq!(text.matches("NoContraction").count(), 2, "{text}");
}

/// An integer kernel keeps its packed values as `OpTypeVector` values.
#[test]
fn integer_packed_values_stay_native_vectors() {
    for elem in [I32, U32] {
        for lanes in [2u8, 4] {
            let g = SpirV
                .lower_kernel(&int_vector_kernel(elem, lanes, 0))
                .expect("lowers");
            let text = &g.source;
            for op in [
                "OpCompositeConstruct",
                "OpCompositeExtract",
                "OpIMul",
                "OpExtInst",
            ] {
                assert!(
                    text.contains(op),
                    "{elem:?} {lanes} {op}:
{text}"
                );
            }
        }
    }
}

#[test]
fn every_lane_of_an_integer_vector_matches_on_a_device() {
    common::require_serialization_lock();
    for elem in [I32, U32] {
        for lanes in [2u8, 3, 4] {
            for store in 0..lanes {
                let Some(gpu) = gpu::Gpu::open("spirv_int_vec") else {
                    return;
                };
                let g = SpirV
                    .lower_kernel(&int_vector_kernel(elem, lanes, store))
                    .expect("lowers");
                if let Some((ok, err)) = validates(g.words().expect("words")) {
                    assert!(
                        ok,
                        "spirv-val rejected the module:
{err}
{}",
                        g.source
                    );
                }
                let (a, b, want) = int_data(elem, lanes, store);
                let got = gpu.run(&g.name, g.words().expect("words"), &[&a, &b]);
                assert_eq!(&got[..want.len()], &want[..], "{elem:?} {lanes} {store}");
            }
        }
    }
}

/// Float `Min`/`Max` stay vectors: `OpIsNan` and `OpSelect`, never `FMin`/`FMax`; every lane on a device.
#[test]
fn float_vector_min_and_max_propagate_nan_on_a_device() {
    common::require_serialization_lock();
    for is_max in [false, true] {
        for lanes in [2u8, 4] {
            for store in 0..lanes {
                let g = SpirV
                    .lower_kernel(&minmax_kernel(lanes, store, is_max))
                    .expect("lowers");
                assert!(g.source.contains("OpTypeVector"), "{}", g.source);
                assert!(g.source.contains("OpIsNan"), "{}", g.source);
                assert!(!g.source.contains("OpExtInst "), "{}", g.source);
                let Some(gpu) = gpu::Gpu::open("spirv_float_minmax") else {
                    return;
                };
                if !gpu
                    .float_controls()
                    .is_some_and(|c| c.denorm_preserve_f32 && c.signed_zero_inf_nan_preserve_f32)
                {
                    common::skip(common::Missing::capability(
                        "DenormPreserve + SignedZeroInfNanPreserve at 32 bits",
                    ));
                    return;
                }
                let words = g.words().expect("words");
                if let Some((ok, err)) = validates(words) {
                    assert!(ok, "spirv-val: {err}\n{}", g.source);
                }
                let (a, b, want) = minmax_data(lanes, store, is_max);
                let got = gpu.run(&g.name, words, &[&a, &b]);
                same(&got[..want.len()], &want)
                    .unwrap_or_else(|e| panic!("max={is_max} {lanes} {store}: {e}"));
            }
        }
    }
}

/// The device with the feature an `F16` or `F64` kernel needs and the float controls its width declares;
/// `None` after a `SKIP (unsupported)` line.
fn wide_device(elem: ElementKind) -> Option<gpu::Gpu> {
    let half = elem == F16;
    let (features, name) = if half {
        (
            DeviceFeatures::new()
                .with_shader_float16()
                .with_storage_buffer16_bit_access(),
            "shaderFloat16 + storageBuffer16BitAccess",
        )
    } else {
        (DeviceFeatures::new().with_shader_float64(), "shaderFloat64")
    };
    let gpu = gpu::Gpu::open_with("wide_float_vec", Some((&features, name)))?;
    let ok = gpu.float_controls().is_some_and(|c| {
        if half {
            c.denorm_preserve_f16 && c.signed_zero_inf_nan_preserve_f16
        } else {
            c.denorm_preserve_f64 && c.signed_zero_inf_nan_preserve_f64
        }
    });
    if !ok {
        common::skip(common::Missing::capability(
            "DenormPreserve + SignedZeroInfNanPreserve at the compute width",
        ));
        return None;
    }
    Some(gpu)
}

/// Mutant: a fused multiply-add differs from the reference, so the unfused run could catch it.
#[test]
fn a_fused_wide_float_vector_would_fail_the_check() {
    for elem in [F16, F64] {
        let (_, _, want, fused) = wide_float_data(elem, 4, 1, None);
        assert!(wide_float_same(elem, &fused, &want).is_err(), "{elem:?}");
    }
}

/// `F16` and `F64` packed values stay vectors; `v * v + v`, `Min` and `Max` per lane on a device.
#[test]
fn every_lane_of_an_f16_or_f64_vector_matches_on_a_device() {
    common::require_serialization_lock();
    for elem in [F16, F64] {
        for op in [None, Some(false), Some(true)] {
            for lanes in [2u8, 4] {
                for store in 0..lanes {
                    let g = SpirV
                        .lower_kernel(&wide_float_kernel(elem, lanes, store, op))
                        .expect("lowers");
                    assert!(g.source.contains("OpTypeVector"), "{}", g.source);
                    let words = g.words().expect("words");
                    if let Some((ok, err)) = validates(words) {
                        assert!(
                            ok,
                            "spirv-val: {err}
{}",
                            g.source
                        );
                    }
                    let Some(gpu) = wide_device(elem) else {
                        break;
                    };
                    let (a, b, want, _) = wide_float_data(elem, lanes, store, op);
                    let got = gpu.run(&g.name, words, &[&a, &b]);
                    wide_float_same(elem, &got[..want.len()], &want)
                        .unwrap_or_else(|e| panic!("{elem:?} {op:?} {lanes} {store}: {e}"));
                }
            }
        }
    }
}
