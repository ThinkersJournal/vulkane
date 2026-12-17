// SPDX-License-Identifier: MIT OR Apache-2.0
//! Live-device test for `PhysicalDevice::cooperative_matrix_properties`: every physical device is asked, each shape it
//! lists is checked to be well formed, and the list is printed per device (run with `--nocapture` to read it).
//!
//! A device that does not advertise `VK_KHR_cooperative_matrix` lists no shapes, which is a capability gap and never
//! fatal; a query that fails is a panic, because "we could not tell" must not read as "none".
//! Without a device the test follows `VULKANE_REQUIRE_DEVICE` like every other live test.

use vulkane_test_support::common;

use vulkane::safe::ApiVersion;

#[test]
fn every_device_lists_well_formed_cooperative_matrix_shapes() {
    let (_instance, devices) =
        match common::instance_and_devices("vulkane-coopmat-test", ApiVersion::V1_0) {
            Ok(v) => v,
            Err(cause) => return common::skip(cause),
        };
    for pd in &devices {
        let name = pd.properties().device_name();
        let shapes = pd
            .cooperative_matrix_properties()
            .unwrap_or_else(|e| panic!("{name}: the cooperative-matrix query failed: {e:?}"));
        eprintln!("coopmat {name}: {} shape(s)", shapes.len());
        for s in &shapes {
            eprintln!(
                "coopmat {name}: M={} N={} K={} A={:?}({}) B={:?}({}) C={:?}({}) R={:?}({}) scope={:?}({}) saturating={}",
                s.m_size(),
                s.n_size(),
                s.k_size(),
                s.a_type(),
                s.a_type_raw(),
                s.b_type(),
                s.b_type_raw(),
                s.c_type(),
                s.c_type_raw(),
                s.result_type(),
                s.result_type_raw(),
                s.scope(),
                s.scope_raw(),
                s.saturating_accumulation(),
            );
            assert!(
                s.m_size() > 0 && s.n_size() > 0 && s.k_size() > 0,
                "{name}: a shape with a zero dimension: {s:?}"
            );
            assert!(
                s.scope().is_some(),
                "{name}: a scope this build cannot name ({}) in {s:?}",
                s.scope_raw()
            );
        }
    }
}
