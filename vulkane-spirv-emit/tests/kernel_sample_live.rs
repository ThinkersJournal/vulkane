// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h on a live device: `Stmt::Sample` of a rank-1 buffer through the SPIR-V emitter, bit for bit against
//! unpopped's CPU oracle.
//!
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::glslang;
use vulkane_test_support::gpu;
use vulkane_test_support::sample_kernel;

use unpopped::backend::Backend;
use unpopped::kernel::Param;
use unpopped_vocab::ElementKind::U32;
use vulkane_spirv_emit::SpirV;

#[test]
fn a_sample_reads_what_the_oracle_reads_on_a_device() {
    common::require_serialization_lock();
    let modules: Vec<_> = sample_kernel::kernels()
        .into_iter()
        .map(|(label, k)| {
            let g = SpirV
                .lower_kernel(&k)
                .unwrap_or_else(|e| panic!("{label}: {e:?}"));
            let words = g.words().expect("words").to_vec();
            if let Some((ok, err)) = glslang::validates(&words) {
                assert!(ok, "{label}: spirv-val rejected the module:\n{err}");
            }
            (label, g.name.clone(), words, sample_kernel::expected(&k))
        })
        .collect();
    // The control: the four modes do not all give one answer.
    assert!(modules.windows(2).all(|w| w[0].3 != w[1].3));
    let Some(gpu) = gpu::Gpu::open("kernel_sample") else {
        return; // skip already declared
    };
    let [table, coords] = sample_kernel::inputs();
    for (label, name, words, expected) in modules {
        let got = gpu.run(&name, &words, &[&table, &coords]);
        assert_eq!(got, expected, "{label}");
    }
}

#[test]
fn a_sample_with_a_strided_view_is_declined() {
    let (_, mut k) = sample_kernel::kernels().remove(0);
    // A scalar parameter that sizes no array makes the buffers strided views, whose extent the shader cannot read.
    k.params.push(Param::scalar("n", U32, 3));
    k.locals.push(unpopped::kernel::LocalDecl::scalar(U32));
    let e = SpirV.lower_kernel(&k).expect_err("declined");
    assert!(format!("{e:?}").contains("`Sample`"), "{e:?}");
}
