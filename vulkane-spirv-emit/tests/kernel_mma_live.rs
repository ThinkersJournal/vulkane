// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` for the dense half-in, `f32`-accumulate `m16n8k16` atom through a 16 x 16 x 16 subgroup cooperative
//! matrix, against a host oracle built from the atom's own id maps; and the declines by name.
//!
//! The device run needs `VK_KHR_cooperative_matrix`, a listed 16 x 16 x 16 half/`f32` shape and subgroups of 32
//! (`mma_device_check`); a device that lacks any says so and skips.

use unpopped::backend::{Backend, LowerError};
use unpopped::kernel::Stmt;
use unpopped::mma::MmaAtom;
use vulkane::safe::{DeviceExtensions, DeviceFeatures};
use vulkane_spirv_emit::{MMA_SUBGROUP_SIZE, SpirV, mma_device_check, required_features};
use vulkane_test_support::mma_kernel::{self as k, CASES, LANES};
use vulkane_test_support::{common, glslang, gpu};

fn atom() -> MmaAtom {
    MmaAtom::nvidia_m16n8k16_f16_f32()
}

fn decline(kernel: &unpopped::kernel::KernelFn) -> String {
    match SpirV.lower_kernel(kernel) {
        Err(LowerError::UnsupportedKernel { detail }) => detail,
        other => panic!("expected UnsupportedKernel, got {other:?}"),
    }
}

#[test]
fn a_dense_half_mma_lowers_through_one_cooperative_matrix_multiply_add() {
    let g = SpirV
        .lower_kernel(&k::mma_kernel(&atom(), LANES, 0))
        .expect("lowers");
    let s = &g.source;
    assert_eq!(
        s.matches("OpCapability CooperativeMatrixKHR").count(),
        1,
        "{s}"
    );
    assert!(s.contains("SPV_KHR_cooperative_matrix"), "{s}");
    assert_eq!(s.matches("OpCooperativeMatrixLoadKHR").count(), 3, "{s}");
    assert_eq!(s.matches("OpCooperativeMatrixMulAddKHR").count(), 1, "{s}");
    assert_eq!(s.matches("OpCooperativeMatrixStoreKHR").count(), 1, "{s}");
    // One barrier after the scatter, one after the store, one closing the statement.
    assert_eq!(s.matches("OpControlBarrier").count(), 3, "{s}");
    let words = g.words().expect("words");
    if let Some((ok, err)) = glslang::validates(words) {
        assert!(ok, "spirv-val rejected the module:\n{err}\n{s}");
    }
    let need = required_features(words).expect("a module");
    assert!(
        need.cooperative_matrix && need.vulkan_memory_model && need.shader_float16,
        "{need:?}"
    );
    assert!(s.contains("OpMemoryModel Logical Vulkan"), "{s}");
}

#[test]
fn every_other_atom_launch_or_operand_declines_by_name() {
    let good = k::mma_kernel(&atom(), LANES, 0);
    // The control: the same kernel lowers.
    assert!(SpirV.lower_kernel(&good).is_ok());
    // Another atom (bf16 inputs): refused by name, here by the IR checker, which sees its fragments are not the atom's.
    let mut other = good.clone();
    patch_atom(&mut other, MmaAtom::nvidia_m16n8k16_bf16_f32());
    let text = decline(&other);
    assert!(text.contains("Mma"), "{text}");
    // Another block size.
    let wide = k::mma_kernel(&atom(), 64, 0);
    assert!(decline(&wide).contains("no cooperative-matrix shape for this atom"));
    // An operand that is not the fragment array the atom needs: refused by the IR checker before this emitter sees it.
    let mut small = good.clone();
    small.allocs[0].elem = unpopped_vocab::ElementKind::F32;
    assert!(SpirV.lower_kernel(&small).is_err());
}

fn patch_atom(kernel: &mut unpopped::kernel::KernelFn, atom: MmaAtom) {
    for s in &mut kernel.body.0 {
        if let Stmt::Mma { atom: a, .. } = s {
            *a = atom.clone();
        }
    }
}

#[test]
fn the_host_check_names_both_subgroup_sizes() {
    assert!(mma_device_check(MMA_SUBGROUP_SIZE).is_ok());
    let err = mma_device_check(64).expect_err("64 is not 32");
    assert!(err.contains("64") && err.contains("32"), "{err}");
}

#[test]
fn a_dense_half_mma_matches_the_oracle_on_a_device() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_float16()
        .with_vulkan_memory_model()
        .with_subgroup_size_control()
        .with_cooperative_matrix();
    let extensions = DeviceExtensions::new()
        .khr_cooperative_matrix()
        .ext_subgroup_size_control();
    let Some(gpu) = gpu::Gpu::open_with_extensions(
        "kernel_mma",
        Some((&features, "shaderFloat16 + cooperativeMatrix")),
        Some(&extensions),
    ) else {
        return; // skip already declared
    };
    eprintln!("mma: {}", gpu.identity());
    if !gpu.lists_half_f32_coopmat_16() {
        eprintln!("mma: SKIP the device does not list the 16x16x16 half/f32 subgroup shape");
        return;
    }
    // The subgroup size the pipeline runs with: the device's own when it is 32, else 32 pinned where the card lets a
    // pipeline pin it; otherwise the host check declines, naming both numbers.
    let default_size = gpu.subgroup_size();
    let pin = (default_size != MMA_SUBGROUP_SIZE && gpu.can_pin_subgroup_size(MMA_SUBGROUP_SIZE))
        .then_some(MMA_SUBGROUP_SIZE);
    let size = pin.unwrap_or(default_size);
    eprintln!(
        "mma: device default subgroup size {default_size}, pinnable range {:?}, running with {size} (pinned: {}), lowering needs {MMA_SUBGROUP_SIZE}",
        gpu.pinnable_subgroup_sizes(),
        pin.is_some()
    );
    if let Err(why) = mma_device_check(size) {
        eprintln!("mma: SKIP {why}");
        return;
    }
    let atom = atom();
    for out_v in 0..atom.values(2) {
        let g = SpirV
            .lower_kernel(&k::mma_kernel(&atom, LANES, out_v))
            .expect("lowers");
        let words = g.words().expect("words").to_vec();
        for case in 0..CASES {
            let inputs = k::inputs(&atom, case);
            let refs: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
            let got = match pin {
                Some(size) => gpu.run_pinned(&g.name, &words, &refs, size),
                None => gpu.run(&g.name, &words, &refs),
            };
            let want = &k::expected(&atom, case)[out_v as usize];
            for lane in 0..LANES as usize {
                let (x, y) = (f32::from_bits(got[lane]), want[lane]);
                assert!(
                    k::ulps(x, y) <= 8,
                    "case {case} D value {out_v} lane {lane}: device {x} oracle {y}"
                );
            }
        }
    }
}
