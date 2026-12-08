// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h in MSL: `U64` element indices in a `U32` kernel. Text pinned; the Metal CI job compiles it
//! (`metal_dump.rs`), nothing here runs it.

use unpopped::backend::Backend;
use vulkane_msl_emit::Msl;
use vulkane_test_support::paged_kernel;

#[test]
fn a_paged_gather_forms_its_index_in_ulong() {
    let s = Msl
        .lower_kernel(&paged_kernel::paged_kernel())
        .expect("MSL lowers the paged gather")
        .source;
    assert!(s.contains("ulong l3 = (ulong)0;"), "{s}");
    assert!(s.contains("16ul"), "{s}");
    // The data stays 32-bit.
    assert!(s.contains("device const uint* b1"), "{s}");
}

#[test]
fn a_64_bit_counter_and_conditions_are_spelled_at_64_bits() {
    let s = Msl
        .lower_kernel(&paged_kernel::wide_conditions_kernel())
        .expect("MSL lowers it")
        .source;
    assert!(s.contains("ulong l0 = (ulong)0;"), "{s}");
    assert!(s.contains("4ul"), "{s}");
}
