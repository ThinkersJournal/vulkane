// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h through HLSL: the paged gather whose element index is formed in `U64`, compiled by `dxc` and run
//! on a device with `shaderInt64`; and its byte-addressed places.

use std::process::Command;

use unpopped::backend::Backend;
use unpopped::kernel::KernelFn;
use vulkane::safe::DeviceFeatures;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::{common, gpu, paged_kernel, raw_kernel};

/// The kernel lowered and compiled by `dxc`; `None` when `dxc` is absent (a failure under `VULKANE_REQUIRE_DXC`).
fn compile(k: &KernelFn) -> (String, String, Option<Vec<u32>>) {
    let g = Hlsl.lower_kernel(k).expect("HLSL lowers it");
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.hlsl"), dir.path().join("k.spv"));
    std::fs::write(&src, &g.source).unwrap();
    let out = Command::new("dxc")
        .args([
            "-T",
            "cs_6_2",
            "-E",
            &g.name,
            "-spirv",
            "-fspv-target-env=vulkan1.1",
        ])
        .arg(&src)
        .arg("-Fo")
        .arg(&spv)
        .output();
    let words = match out {
        Ok(o) => {
            assert!(
                o.status.success(),
                "dxc failed:\n{}\n{}",
                String::from_utf8_lossy(&o.stderr),
                g.source
            );
            Some(
                std::fs::read(&spv)
                    .unwrap()
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect(),
            )
        }
        Err(e) => {
            assert!(
                std::env::var_os("VULKANE_REQUIRE_DXC").is_none(),
                "VULKANE_REQUIRE_DXC is set but `dxc` could not be run: {e}"
            );
            None
        }
    };
    (g.name, g.source, words)
}

#[test]
fn a_paged_gather_with_a_64_bit_index_reads_through_the_table_through_hlsl() {
    common::require_serialization_lock();
    let (name, source, words) = compile(&paged_kernel::paged_kernel());
    assert!(source.contains("uint64_t l3"), "{source}");
    let Some(words) = words else {
        return;
    };
    let features = DeviceFeatures::new().with_shader_int64();
    let Some(gpu) = gpu::Gpu::open_with("hlsl_kernel_paged", Some((&features, "shaderInt64")))
    else {
        return;
    };
    let (table, data) = (paged_kernel::table(), paged_kernel::data());
    let got = gpu.run(&name, &words, &[&table, &data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, paged_kernel::expected(t as u32), "thread {t}");
    }
}

#[test]
fn a_32_bit_kernel_with_64_bit_conditions_and_counter_compiles_through_hlsl() {
    let _ = compile(&paged_kernel::wide_conditions_kernel());
}

#[test]
fn byte_addressed_loads_and_stores_reach_the_right_cells_through_hlsl() {
    common::require_serialization_lock();
    let (name, _, words) = compile(&raw_kernel::raw_kernel());
    let Some(words) = words else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open_with("hlsl_kernel_raw", None) else {
        return;
    };
    let data = raw_kernel::data();
    let got = gpu.run(&name, &words, &[&data]);
    for (t, &w) in got.iter().enumerate() {
        assert_eq!(w, raw_kernel::expected(t as u32), "thread {t}");
    }
}

#[test]
fn a_punned_load_and_store_keep_the_bits_through_hlsl() {
    common::require_serialization_lock();
    let (name, source, words) = compile(&raw_kernel::punned());
    assert!(
        source.contains("asint(") && source.contains("asuint("),
        "{source}"
    );
    let Some(words) = words else {
        return;
    };
    let Some(gpu) = gpu::Gpu::open_with("hlsl_kernel_pun", None) else {
        return;
    };
    let got = gpu.run(&name, &words, &[&raw_kernel::punned_data()]);
    for (t, &w) in got.iter().enumerate() {
        let want = raw_kernel::expected(t as u32) | 0x8000_0000;
        assert_eq!(w, want, "thread {t}");
    }
}

/// An index of 2^32 + 5 reaches no cell of a 256-cell buffer: not the cell `5` its low word names.
#[test]
fn an_index_above_the_32_bit_range_does_not_reach_a_low_cell_through_hlsl() {
    common::require_serialization_lock();

    for (name, kernel, store) in [
        ("store", paged_kernel::far_store_kernel(), true),
        ("load", paged_kernel::far_load_kernel(), false),
    ] {
        let (name_, source, words) = compile(&kernel);
        assert!(source.contains("2147483647"), "{source}");
        let Some(words) = words else {
            return; // skip already declared
        };
        let features = DeviceFeatures::new()
            .with_shader_int64()
            .with_robust_buffer_access();
        let Some(gpu) = gpu::Gpu::open_with(
            "hlsl_kernel_far_index",
            Some((&features, "shaderInt64 + robustBufferAccess")),
        ) else {
            return;
        };
        eprintln!(
            "hlsl far index {name}: {} (robustBufferAccess on)",
            gpu.identity()
        );
        let data = paged_kernel::data();
        let got = gpu.run(&name_, &words, &[&data]);
        let cell5 = data[5];
        if store {
            // The cell `5` keeps its value.
            assert!(got.iter().all(|&w| w == cell5), "store: {got:?}");
        } else {
            // The read does not come from the cell `5`.
            assert!(got.iter().all(|&w| w != cell5), "load: {got:?}");
        }
    }
}
