// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 9h through HLSL: `Stmt::Print` as `printf`, compiled by `dxc` when it is installed.
//!
//! Without `dxc` the compile is reported as not run, unless `VULKANE_REQUIRE_DXC` is set, which makes it a failure.

use std::process::Command;

use unpopped::backend::Backend;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::print_kernel;

#[test]
fn a_print_is_written_as_printf_and_dxc_compiles_it() {
    let g = Hlsl
        .lower_kernel(&print_kernel::int_kernel())
        .expect("lowers");
    assert!(
        g.source
            .contains("printf(\"at 100%% \\\"q\\\" \\\\ i=%d u=%u\\n\""),
        "{}",
        g.source
    );
    assert!(g.source.contains("printf(\"inside\\n\");"), "{}", g.source);

    let dir = tempfile::tempdir().expect("a temporary directory");
    let source = dir.path().join("print.hlsl");
    std::fs::write(&source, &g.source).expect("writes");
    let compiled = Command::new("dxc")
        .args(["-spirv", "-T", "cs_6_2", "-E", &g.name, "-Fo"])
        .arg(dir.path().join("print.spv"))
        .arg(&source)
        .output();
    match compiled {
        Ok(out) => assert!(
            out.status.success(),
            "dxc rejected the module:\n{}\n{}",
            String::from_utf8_lossy(&out.stderr),
            g.source
        ),
        Err(e) => {
            assert!(
                std::env::var_os("VULKANE_REQUIRE_DXC").is_none(),
                "dxc is required and did not start: {e}"
            );
            println!("NOT RUN: dxc did not start: {e}");
        }
    }
}

#[test]
fn a_float_kernel_with_a_print_is_still_declined() {
    assert!(Hlsl.lower_kernel(&print_kernel::float_kernel()).is_err());
}
