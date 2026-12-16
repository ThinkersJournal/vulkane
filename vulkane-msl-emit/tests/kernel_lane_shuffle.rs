// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::LaneShuffle` in MSL: one statement gives each result the source lane the constant list names. The words it gives are the
//! other emitters' device tests; a Metal device is not available here.

use unpopped::backend::Backend;
use vulkane_msl_emit::Msl;
use vulkane_test_support::lane_shuffle_kernel as shuffle;

#[test]
fn each_result_takes_the_listed_lane() {
    let m = Msl.lower_kernel(&shuffle::kernel()).expect("lowers");
    for (i, lane) in shuffle::LANES.into_iter().enumerate() {
        let want = format!("l{} = (l0 + {lane}", 1 + i);
        assert!(m.source.contains(&want), "{want}: {}", m.source);
    }
}
