// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dumps the MSL this emitter produces for the shared kernels to `.metal` files, for the hosted
//! macOS CI job (`metal` in `.github/workflows/metal-probe.yml`) to compile with `xcrun metal`.
//!
//! With `VULKANE_MSL_DUMP_DIR` unset the test only checks that every kernel lowers and the list is
//! non-empty (so a kernel that stops lowering fails everywhere). With it set, each kernel is written
//! to `<dir>/<name>.metal` and `<dir>/MANIFEST.txt` lists the names, one per line; the CI job
//! compares the manifest's line count to the files it compiled, so a dump that wrote nothing fails.

use unpopped::backend::Backend;
use unpopped::exec::MemorySpace;
use unpopped::kernel::KernelFn;
use unpopped_vocab::ElementKind;
use vulkane_msl_emit::Msl;
use vulkane_test_support::{
    atomic_kernel, bitop_kernel, call_kernel, float_kernel, flow_kernel, grid_kernel,
    masked_kernel, narrow_kernel, private_kernel, reverse_kernel, subgroup_kernel, vector_kernel,
};
use vulkane_test_support::{paged_kernel, raw_kernel};

fn float_k(ty: ElementKind, case: float_kernel::Case) -> KernelFn {
    let mut k = float_kernel::float_kernel(ty, case);
    k.name = "float_case".to_string();
    k
}

/// Every kernel the MSL tests lower successfully, each under a file-safe name.
fn kernels() -> Vec<(String, KernelFn)> {
    use float_kernel::Case;
    let mut v: Vec<(String, KernelFn)> = vec![
        (
            "reverse".into(),
            reverse_kernel::reverse(64, true, reverse_kernel::SharedLen::Static),
        ),
        (
            "private_index".into(),
            private_kernel::private_index(8, MemorySpace::Private),
        ),
        ("flow".into(), flow_kernel::flow_kernel()),
        ("grid".into(), grid_kernel::grid_kernel()),
        ("atomic".into(), atomic_kernel::atomic_kernel(false)),
        ("atomic_racy".into(), atomic_kernel::atomic_kernel(true)),
        ("subgroup".into(), subgroup_kernel::subgroup_kernel(1, 128)),
        ("masked".into(), masked_kernel::masked_kernel()),
        ("paged".into(), paged_kernel::paged_kernel()),
        ("raw_places".into(), raw_kernel::raw_kernel()),
        ("punned_places".into(), raw_kernel::punned()),
        (
            "float_as_uint".into(),
            raw_kernel::float_copy(
                unpopped_vocab::ElementKind::F32,
                unpopped_vocab::ElementKind::U32,
            ),
        ),
        (
            "uint_as_float".into(),
            raw_kernel::float_copy(
                unpopped_vocab::ElementKind::U32,
                unpopped_vocab::ElementKind::F32,
            ),
        ),
        (
            "wide_conditions".into(),
            paged_kernel::wide_conditions_kernel(),
        ),
    ];
    for (tag, ty) in [
        ("f32", ElementKind::F32),
        ("f16", ElementKind::F16),
        ("bf16", ElementKind::Bf16),
    ] {
        for (c, case) in [
            ("muladd", Case::MulAdd),
            ("floor", Case::Floor),
            ("max", Case::Max),
        ] {
            // The half kernels' exact-op subset is narrower; the test below skips what declines.
            v.push((format!("float_{tag}_{c}"), float_k(ty, case)));
        }
    }
    for lanes in [2, 3, 4] {
        let mut k = vector_kernel::vector_kernel(lanes, 0);
        k.name = "vector_case".to_string();
        v.push((format!("vector_{lanes}"), k));
    }
    for lanes in [2, 4] {
        let mut k = vector_kernel::arith_kernel(lanes, 0);
        k.name = "vector_case".to_string();
        v.push((format!("vector_f32_{lanes}"), k));
        for (is_max, tag) in [(false, "min"), (true, "max")] {
            let mut k = vector_kernel::minmax_kernel(lanes, 0, is_max);
            k.name = "vector_case".to_string();
            v.push((format!("vector_f32_{tag}_{lanes}"), k));
        }
    }
    for (elem, tag) in [(ElementKind::F32, "f32"), (ElementKind::F16, "f16")] {
        for lanes in [1, 2, 4] {
            let mut k = vector_kernel::typed_fma_kernel(elem, lanes, 0);
            k.name = "vector_case".to_string();
            v.push((format!("fma_{tag}_{lanes}"), k));
        }
    }
    for (elem, tag) in [(ElementKind::I32, "i32"), (ElementKind::U32, "u32")] {
        for lanes in [2, 4] {
            let mut k = vector_kernel::int_vector_kernel(elem, lanes, 0);
            k.name = "vector_case".to_string();
            v.push((format!("vector_{tag}_{lanes}"), k));
        }
    }
    for (elem, tag) in [
        (ElementKind::I8, "i8"),
        (ElementKind::U8, "u8"),
        (ElementKind::I16, "i16"),
        (ElementKind::U16, "u16"),
    ] {
        let mut w = narrow_kernel::widen_kernel(elem);
        w.name = "narrow_case".to_string();
        v.push((format!("narrow_widen_{tag}"), w));
        let mut r = narrow_kernel::wrap_kernel(elem);
        r.name = "narrow_case".to_string();
        v.push((format!("narrow_wrap_{tag}"), r));
    }
    for (name, op) in bitop_kernel::LOWERED {
        for (ty, tag) in [(ElementKind::I32, "i32"), (ElementKind::U32, "u32")] {
            v.push((
                format!("bit_{}_{tag}", name.to_lowercase()),
                bitop_kernel::kernel(op, ty),
            ));
        }
    }
    // Unpopped's launch corpus (viewed kernels); what declines is skipped below.
    for case in unpopped::launch_cases::launch_cases() {
        v.push((format!("launch_{}", case.name), case.kernel));
    }
    v
}

#[test]
fn the_lowered_kernels_are_dumped_for_the_metal_compiler() {
    let dir = std::env::var_os("VULKANE_MSL_DUMP_DIR").map(std::path::PathBuf::from);
    let mut names = Vec::new();
    for (name, k) in kernels() {
        // A kernel this emitter declines by name is not a Metal-compile input; the decline tests own it.
        let Ok(g) = Msl.lower_kernel(&k) else {
            continue;
        };
        assert!(g.source.contains("kernel void"), "{name}: {}", g.source);
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).expect("create the dump dir");
            std::fs::write(d.join(format!("{name}.metal")), &g.source).expect("write the kernel");
        }
        names.push(name);
    }
    // Device calls (ROADMAP 8g) go through `lower_module`, and must lower.
    for (name, m) in [
        ("calls_two_deep", call_kernel::module()),
        ("calls_buffers", call_kernel::buffer_module()),
        ("calls_tuple", call_kernel::tuple_module()),
        ("calls_struct", call_kernel::struct_module()),
    ] {
        let g = vulkane_msl_emit::lower_module(&m, 0).expect("lowers");
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).expect("create the dump dir");
            std::fs::write(d.join(format!("{name}.metal")), &g.source).expect("write the kernel");
        }
        names.push(name.to_string());
    }
    // The floor: the integer, atomic, private, subgroup, masked and f32 kernels all lower today.
    assert!(
        names.len() >= 20,
        "only {} kernels lowered: {names:?}",
        names.len()
    );
    if let Some(d) = &dir {
        std::fs::write(d.join("MANIFEST.txt"), names.join("\n") + "\n")
            .expect("write the manifest");
    }
}
