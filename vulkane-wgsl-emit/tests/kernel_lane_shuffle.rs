// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` through WGSL (compiled by naga): one thread reorders four values by a constant lane list, run on a device.
//!
//! Without a device the live test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;
use vulkane_test_support::gpu;
use vulkane_test_support::lane_shuffle_kernel as shuffle;

use unpopped::backend::Backend;
use vulkane_wgsl_emit::Wgsl;

/// Parse and validate `source` with naga; the SPIR-V words naga writes for it.
fn naga_words(source: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("naga validation: {e:?}\n{source}"));
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .expect("naga writes SPIR-V")
}

#[test]
fn a_lane_shuffle_gives_the_listed_order_on_a_device_through_wgsl() {
    common::require_serialization_lock();
    let g = Wgsl.lower_kernel(&shuffle::kernel()).expect("lowers");
    let words = naga_words(&g.source);
    let Some(gpu) = gpu::Gpu::open("wgsl_kernel_lane_shuffle") else {
        return; // skip already declared
    };
    let data = shuffle::data();
    let got = gpu.run(&g.name, &words, &[&data]);
    for (&x, &y) in data.iter().zip(&got) {
        assert_eq!(y, shuffle::expected(x), "input {x}");
    }
}
