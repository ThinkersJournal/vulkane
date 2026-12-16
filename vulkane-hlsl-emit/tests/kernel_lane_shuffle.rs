// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` in HLSL: one statement gives each result the source lane the constant list names. This crate's own dialect
//! lowers it, because `fishstringer-slang-emit` declines it.

use unpopped::backend::Backend;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::lane_shuffle_kernel as shuffle;

#[test]
fn each_result_takes_the_listed_lane() {
    let k = Hlsl.lower_kernel(&shuffle::kernel()).expect("lowers");
    for (i, lane) in shuffle::LANES.into_iter().enumerate() {
        let want = format!("l{} = (l0 + {lane}", 1 + i);
        assert!(k.source.contains(&want), "{want}: {}", k.source);
    }
}
