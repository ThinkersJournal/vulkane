// SPDX-License-Identifier: MIT OR Apache-2.0
//! A shared array whose element type is not the compute dtype, on a live device: an `F32` kernel with an `F16`
//! workgroup array (`alloc_elem_kernel`). The unit checks need no device: the module declares `Float16` and passes
//! `spirv-val`, and the same array in an integer kernel is still declined.

use vulkane::safe::DeviceFeatures;
use vulkane_test_support::alloc_elem_kernel as k;
use vulkane_test_support::{common, gpu};

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped_vocab::ElementKind::F16;
use vulkane_spirv_emit::SpirV;

#[test]
fn an_f16_workgroup_array_in_an_f32_kernel_lowers_and_declares_float16() {
    let g = SpirV
        .lower_kernel(&k::half_scratch_kernel())
        .expect("an F16 array in an F32 kernel lowers");
    assert!(g.source.contains("OpCapability Float16"), "{}", g.source);
    assert!(g.source.contains("Workgroup"), "{}", g.source);
}

#[test]
fn an_f16_array_in_an_integer_kernel_is_still_declined() {
    let mut int_kernel =
        vulkane_test_support::private_kernel::private_index(64, MemorySpace::Shared);
    int_kernel.allocs.push(AllocDecl::new(
        "halves",
        MemorySpace::Shared,
        F16,
        Extent::Static(4),
    ));
    let err = SpirV
        .lower_kernel(&int_kernel)
        .expect_err("not a float kernel");
    assert!(
        format!("{err:?}").contains("not a static shared array"),
        "{err:?}"
    );
}

#[test]
fn an_f16_workgroup_array_in_an_f32_kernel_round_trips_halves_on_a_device() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_float16()
        .with_storage_buffer16_bit_access();
    let Some(gpu) = gpu::Gpu::open_with(
        "kernel_alloc_elems",
        Some((&features, "shaderFloat16 + storageBuffer16BitAccess")),
    ) else {
        return; // skip already declared
    };
    let g = SpirV
        .lower_kernel(&k::half_scratch_kernel())
        .expect("lowers");
    let words = g.words().expect("words").to_vec();
    let a = k::input();
    let bits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
    let got = gpu.run(&g.name, &words, &[&bits, &k::partner()]);
    let want: Vec<u32> = (0..a.len()).map(|t| k::expected(&a, t)).collect();
    assert_eq!(got, want);
    // Control: the rounding is visible, so a kernel that kept `f32` in the array could not pass.
    assert!(
        a.iter()
            .enumerate()
            .any(|(t, v)| { k::expected(&a, t) != a[t ^ 1].to_bits() && v.is_finite() })
    );
}
