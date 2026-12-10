// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8h in MSL: `U64` element indices in a `U32` kernel. Text pinned; the Metal CI job compiles it
//! (`metal_dump.rs`), nothing here runs it.

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind;
use vulkane_msl_emit::Msl;
use vulkane_test_support::{paged_kernel, raw_kernel};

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

#[test]
fn a_byte_offset_is_spelled_as_a_shifted_element_index() {
    let s = Msl
        .lower_kernel(&raw_kernel::raw_kernel())
        .expect("MSL lowers the raw places")
        .source;
    for array in ["b0[((", "a0[((", "b1[(("] {
        assert!(s.contains(array), "{array}: {s}");
    }
    assert_eq!(s.matches(">> 2)]").count(), 4, "{s}");
}

#[test]
fn a_type_pun_is_spelled_as_as_type_into_a_local_of_the_accessed_type() {
    let s = Msl
        .lower_kernel(&raw_kernel::punned())
        .expect("MSL lowers a same-size pun")
        .source;
    assert!(s.contains("int l0 = "), "{s}");
    assert!(
        s.contains("as_type<int>(") && s.contains("as_type<uint>("),
        "{s}"
    );
    // An integer local in a float kernel must not be a `float`: that would convert the bits.
    let k = raw_kernel::float_copy(ElementKind::F32, ElementKind::U32);
    let s = Msl.lower_kernel(&k).expect("MSL lowers it").source;
    assert!(s.contains("uint l0 = "), "{s}");
    assert!(
        s.contains("as_type<uint>(") && s.contains("as_type<float>("),
        "{s}"
    );
}
