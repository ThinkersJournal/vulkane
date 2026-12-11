// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h through GLSL: `Stmt::Sample` of a rank-1 buffer, compiled by `glslangValidator`, run on a device and
//! compared bit for bit with unpopped's CPU oracle.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::sample_kernel;

use glslang::{glslang_words, validates};
use unpopped::backend::Backend;
use vulkane_glsl_emit::Glsl;

#[test]
fn a_sample_reads_what_the_oracle_reads_through_glsl() {
    common::require_serialization_lock();
    let mut modules = Vec::new();
    for (label, k) in sample_kernel::kernels() {
        let g = Glsl
            .lower_kernel(&k)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        let Some(words) = glslang_words(&g) else {
            return; // skip already declared
        };
        if let Some((ok, err)) = validates(&words) {
            assert!(
                ok,
                "{label}: spirv-val rejected the module:\n{err}\n{}",
                g.source
            );
        }
        modules.push((label, words, sample_kernel::expected(&k)));
    }
    let Some(gpu) = gpu::Gpu::open_with("glsl_kernel_sample", None) else {
        return;
    };
    let [table, coords] = sample_kernel::inputs();
    for (label, words, expected) in modules {
        let got = gpu.run("main", &words, &[&table, &coords]);
        assert_eq!(got, expected, "{label}");
    }
}
