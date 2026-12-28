// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped's shared launch corpus (`unpopped::launch_cases`) through MSL. **Text and interface only:** there is no
//! Metal device here, so no result is compared; the Metal CI job compiles these kernels (`metal_dump.rs`).

use unpopped::backend::Backend;
use unpopped::launch_cases::launch_cases;
use vulkane_msl_emit::Msl;

/// Float divide.
const DECLINED: [&str; 7] = [
    "div_f32", "f16_add", "bf16_add", "f16_fma", "bf16_fma", "u4_copy", "i4_copy",
];

/// Narrow-float and packed-integer kernels (unpopped 0.166 corpus): the compute dtype is one lane type, so a F16/Bf16
/// operand, a packed U4/I4 buffer and a scalar parameter in a narrow kernel are refused by name, not lowered.
const NARROW: [&str; 6] = [
    "f16_add", "bf16_add", "f16_fma", "bf16_fma", "u4_copy", "i4_copy",
];

/// The reasons a narrow-dtype case is declined by name.
fn narrow_reason(msg: &str) -> bool {
    [
        "compute dtype",
        "scalar parameter is not lowered",
        "float-control",
    ]
    .iter()
    .any(|r| msg.contains(r))
}

#[test]
fn every_case_is_lowered_with_its_params_block_or_is_a_named_decline() {
    let mut declined = Vec::new();
    for case in launch_cases() {
        match Msl.lower_kernel(&case.kernel) {
            Ok(k) => {
                assert!(
                    k.source.contains("constant Params& params"),
                    "{}: {}",
                    case.name,
                    k.source
                );
                assert!(!k.source.contains("const msl "), "{}", k.source);
                let block = k.interface().as_ref().and_then(|i| i.params_block.as_ref());
                assert!(block.is_some(), "{}: no params block", case.name);
            }
            Err(e) => {
                let msg = e.to_string();
                let right_reason = if NARROW.contains(&case.name.as_str()) {
                    narrow_reason(&msg)
                } else {
                    msg.contains("2.5 ULP")
                };
                assert!(right_reason, "{}: {e}", case.name);
                declined.push(case.name);
            }
        }
    }
    assert_eq!(declined, DECLINED);
}
