// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped's shared launch corpus (`unpopped::launch_cases`) through MSL. **Text and interface only:** there is no
//! Metal device here, so no result is compared; the Metal CI job compiles these kernels (`metal_dump.rs`).

use unpopped::backend::Backend;
use unpopped::launch_cases::launch_cases;
use vulkane_msl_emit::Msl;

/// Float divide.
/// `params_block_i32`: a struct parameter (unpopped `ParamKind::Struct`) is not lowered by any emitter here yet.
const DECLINED: [&str; 2] = ["div_f32", "params_block_i32"];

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
                assert!(
                    (case.name == "params_block_i32" && e.to_string().contains("param"))
                        || e.to_string().contains("2.5 ULP"),
                    "{}: {e}",
                    case.name
                );
                declined.push(case.name);
            }
        }
    }
    assert_eq!(declined, DECLINED);
}
