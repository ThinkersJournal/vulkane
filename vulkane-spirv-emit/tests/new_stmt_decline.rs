// SPDX-License-Identifier: MIT OR Apache-2.0
//! The statements unpopped 0.166.9 added are refused with a typed error, never silently dropped or lowered.
//!
//! Each row pins the text of the gate that refuses the published fixture. A statement stopped by an earlier, general gate
//! names that gate; lifting the gate fails this test, so the statement then gets its own decision.

use unpopped::backend::{Backend, LowerError};
use unpopped::fixtures::{Fixture, fixture};
use unpopped::kernel::{check_kernel, check_module};
use vulkane_spirv_emit::SpirV;

#[test]
fn every_new_statement_is_refused() {
    for (name, why) in [
        ("ImageQuery", "`Stmt::ImageQuery` is not lowered"),
        ("SurfaceStore", "`Stmt::SurfaceStore` is not lowered"),
        (
            "MarkedMaskedLoad",
            "`Stmt::MarkedMaskedLoad` is not lowered",
        ),
        ("AtomicRmwL2", "`Stmt::AtomicRmwL2` is not lowered"),
        ("LaneFact", "`Stmt::LaneFact` is not lowered"),
        (
            "ReleaseAsyncGlobal",
            "`Stmt::ReleaseAsyncGlobal` is not lowered",
        ),
        (
            "CopyTensorMulticast",
            "allocation `bar` is not a static shared array",
        ),
    ] {
        let found = fixture(name).unwrap_or_else(|| panic!("{name}: no published fixture"));
        // The checker must accept the fixture, so that the refusal below is the emitter's own.
        let kernel = match &found {
            Fixture::Kernel(k) => {
                check_kernel(k).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                k.clone()
            }
            Fixture::Module { module, entry } => {
                check_module(module, *entry).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                module.fns[*entry as usize].clone()
            }
            other => panic!("{name}: unknown fixture shape {other:?}"),
        };
        // Some fixtures have no launch shape, which every emitter refuses before it reads the body.
        let mut kernel = kernel;
        if kernel.launch.is_none() {
            let donor = fixture("ImageQuery");
            let Some(Fixture::Kernel(donor)) = donor else {
                panic!("the ImageQuery fixture is a kernel with a launch shape");
            };
            kernel.launch = donor.launch;
        }
        match SpirV.lower_kernel(&kernel) {
            Err(LowerError::UnsupportedKernel { detail }) => {
                assert!(
                    detail.contains(why),
                    "{name}: expected {why:?}, got: {detail}"
                );
            }
            other => panic!("{name}: expected the typed refusal, got {other:?}"),
        }
    }
}
