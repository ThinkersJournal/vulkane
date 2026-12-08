// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed values (`vec2`, `vec4`) in an `F32` kernel through GLSL (the kernel of `vulkane-spirv-emit`'s
//! `vector_kernel` support): `Pack`, lane-wise `Add`/`Mul`/`Max` and `Extract`, with a lane swap that
//! reads the lanes it overwrites. The two- and four-lane float kernels keep native vectors; the three-lane one is
//! scalarized. One device run per lane, bit-exact against
//! native `f32`; the fused, unswapped and swap-in-place mutants each differ from the reference.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::vector_kernel;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use unpopped::ir::{ScalarExpr as E, UnaryOp};
use unpopped::kernel::Stmt;
use unpopped_vocab::ElementKind::{self, F16, F64};
use unpopped_vocab::ElementKind::{I32, U32};
use vector_kernel::{
    Variant, data, int_data, int_vector_kernel, minmax_data, minmax_kernel, same, vector_kernel,
    wide_float_data, wide_float_kernel, wide_float_same,
};
use vulkane::safe::DeviceFeatures;
use vulkane_glsl_emit::Glsl;

fn run(tag: &str, lanes: u8, store: u8) -> Option<Vec<u32>> {
    common::require_serialization_lock();
    let gpu = gpu::Gpu::open(tag)?;
    let g = Glsl
        .lower_kernel(&vector_kernel(lanes, store))
        .expect("GLSL lowers the vector kernel");
    let words = glslang_words(&g)?;
    if let Some((ok, err)) = validates(&words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{}", g.source);
    }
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
    Some(gpu.run("main", &words, &[&a, &b]))
}

#[test]
fn every_lane_of_vec2_vec3_and_vec4_matches_native_f32_on_a_device_through_glsl() {
    for lanes in [2u8, 3, 4] {
        for store in 0..lanes {
            let Some(got) = run(&format!("glsl_vec{lanes}_lane{store}"), lanes, store) else {
                return; // skip already declared
            };
            let (_, _, want) = data(lanes, store, Variant::Right);
            same(&got, &want).unwrap_or_else(|e| panic!("vec{lanes} lane {store}: {e}"));
        }
    }
}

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
    }
}

/// Two- and four-lane float kernels keep `precise` vectors; three lanes are scalarized and declare none.
#[test]
fn float_packed_values_are_precise_vectors_unless_the_kernel_is_scalarized() {
    let g = Glsl.lower_kernel(&vector_kernel(2, 0)).expect("lowers");
    assert!(
        g.source.contains("precise vec2 l2 = vec2(0.0);"),
        "{}",
        g.source
    );
    assert!(!g.source.contains("l3"), "{}", g.source);
    let g = Glsl.lower_kernel(&vector_kernel(4, 0)).expect("lowers");
    assert!(
        g.source.contains("precise vec4 l2 = vec4(0.0);"),
        "{}",
        g.source
    );
    let g = Glsl.lower_kernel(&vector_kernel(3, 0)).expect("lowers");
    assert!(!g.source.contains("vec3 l"), "{}", g.source);
    assert!(
        g.source.matches("precise float l").count() >= 7,
        "{}",
        g.source
    );
}

/// A packed operand of an operator that is not lane-wise has no rewrite: a typed decline naming it.
#[test]
fn a_non_lane_wise_operator_on_a_packed_value_is_a_typed_decline() {
    let mut k = vector_kernel(2, 0);
    for s in &mut k.body.0 {
        if let Stmt::Assign { value, .. } = s {
            if !matches!(value, E::Pack(_)) {
                *value = E::Unary(UnaryOp::Neg, Box::new(E::Local(2)));
                break;
            }
        }
    }
    let err = Glsl.lower_kernel(&k).expect_err("declined");
    let text = format!("{err:?}");
    assert!(
        text.contains("Unary") && text.contains("lane-wise"),
        "{text}"
    );
}

/// A whole-vector load or store passes the checker and is a typed decline here.
#[test]
fn a_whole_vector_load_or_store_is_a_typed_decline() {
    let base = vector_kernel(2, 0);
    let (mut load, mut store) = (base.clone(), base.clone());
    for s in &mut load.body.0 {
        if let Stmt::Let { local: 2, .. } = s {
            let Stmt::Load { place, .. } = base.body.0[0].clone() else {
                panic!("the kernel starts with a load");
            };
            *s = Stmt::Load { local: 2, place };
        }
    }
    for s in &mut store.body.0 {
        if let Stmt::Store { value, .. } = s {
            *value = E::Local(2);
        }
    }
    for (what, k) in [("load", load), ("store", store)] {
        unpopped::kernel::check_kernel(&k).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let err = Glsl.lower_kernel(&k).expect_err(what);
        let text = format!("{err:?}");
        assert!(text.contains("used whole"), "{what}: {text}");
    }
}

/// Three lanes are outside the native set, so the kernel is scalarized and declares no vector.
#[test]
fn a_scalarized_integer_kernel_declares_no_vector() {
    for elem in [I32, U32] {
        let g = Glsl
            .lower_kernel(&int_vector_kernel(elem, 3, 0))
            .expect("lowers");
        assert!(!g.source.contains("vec3 l"), "{}", g.source);
    }
}

/// An integer kernel keeps its packed values as `ivec`/`uvec`.
#[test]
fn integer_packed_values_stay_native_vectors() {
    for (elem, ty) in [(I32, "ivec"), (U32, "uvec")] {
        for lanes in [2u8, 4] {
            let g = Glsl
                .lower_kernel(&int_vector_kernel(elem, lanes, 0))
                .expect("lowers");
            let decl = format!("{ty}{lanes} l2 = {ty}{lanes}(0);");
            assert!(g.source.contains(&decl), "{}", g.source);
            assert!(!g.source.contains("l3"), "{}", g.source);
            assert!(g.source.contains("max(min("), "{}", g.source);
        }
    }
}

#[test]
fn every_lane_of_an_integer_vector_matches_on_a_device_through_glsl() {
    common::require_serialization_lock();
    for elem in [I32, U32] {
        for lanes in [2u8, 3, 4] {
            for store in 0..lanes {
                let Some(gpu) = gpu::Gpu::open("glsl_int_vec") else {
                    return;
                };
                let g = Glsl
                    .lower_kernel(&int_vector_kernel(elem, lanes, store))
                    .expect("lowers");
                let Some(words) = glslang_words(&g) else {
                    return;
                };
                if let Some((ok, err)) = validates(&words) {
                    assert!(
                        ok,
                        "spirv-val rejected the module:
{err}
{}",
                        g.source
                    );
                }
                let (a, b, want) = int_data(elem, lanes, store);
                let got = gpu.run("main", &words, &[&a, &b]);
                assert_eq!(&got[..want.len()], &want[..], "{elem:?} {lanes} {store}");
            }
        }
    }
}

/// Float `Min`/`Max` stay vectors, spelled as boolean `mix`es (never `min`/`max`); every lane on a device.
#[test]
fn float_vector_min_and_max_propagate_nan_on_a_device_through_glsl() {
    common::require_serialization_lock();
    for is_max in [false, true] {
        for lanes in [2u8, 4] {
            for store in 0..lanes {
                let g = Glsl
                    .lower_kernel(&minmax_kernel(lanes, store, is_max))
                    .expect("lowers");
                assert!(g.source.contains("mix(mix(mix("), "{}", g.source);
                assert!(!g.source.contains("max("), "{}", g.source);
                assert!(!g.source.contains("min("), "{}", g.source);
                let Some(gpu) = gpu::Gpu::open("glsl_float_minmax") else {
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
                let Some(words) = glslang_words(&g) else {
                    return;
                };
                if let Some((ok, err)) = validates(&words) {
                    assert!(ok, "spirv-val: {err}\n{}", g.source);
                }
                let (a, b, want) = minmax_data(lanes, store, is_max);
                let got = gpu.run("main", &words, &[&a, &b]);
                same(&got[..want.len()], &want)
                    .unwrap_or_else(|e| panic!("max={is_max} {lanes} {store}: {e}"));
            }
        }
    }
}

/// Mutant: the reference of `Min` differs from that of `Max`, so a swapped comparison fails the run.
#[test]
fn a_swapped_float_vector_comparison_would_fail_the_check() {
    assert!(same(&minmax_data(4, 0, false).2, &minmax_data(4, 0, true).2).is_err());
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

/// `F16` and `F64` packed values are `precise` `f16vec`s and `dvec`s; every lane on a device.
#[test]
fn every_lane_of_an_f16_or_f64_vector_matches_on_a_device_through_glsl() {
    common::require_serialization_lock();
    for (elem, prefix) in [(F16, "f16vec"), (F64, "dvec")] {
        for op in [None, Some(false), Some(true)] {
            for lanes in [2u8, 4] {
                for store in 0..lanes {
                    let g = Glsl
                        .lower_kernel(&wide_float_kernel(elem, lanes, store, op))
                        .expect("lowers");
                    let decl = format!("precise {prefix}{lanes} l2");
                    assert!(g.source.contains(&decl), "{}", g.source);
                    let Some(words) = glslang_words(&g) else {
                        return;
                    };
                    if let Some((ok, err)) = validates(&words) {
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
                    let got = gpu.run("main", &words, &[&a, &b]);
                    wide_float_same(elem, &got[..want.len()], &want)
                        .unwrap_or_else(|e| panic!("{elem:?} {op:?} {lanes} {store}: {e}"));
                }
            }
        }
    }
}
