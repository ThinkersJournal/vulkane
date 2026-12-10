// SPDX-License-Identifier: MIT OR Apache-2.0
//! `I64`/`U64` kernels and 64-bit integer atomics through this crate's own HLSL dialect (ROADMAP rows 8d, 8e):
//! the kernels `fishstringer-slang-emit` declines. Compiled by `dxc`, validated by `spirv-val`, run on a device.
//! A device without the features prints a `SKIP (unsupported)` line naming them. The plain-add control is
//! reported, not asserted.

use std::process::Command;

use unpopped::backend::Backend;
use unpopped_vocab::ElementKind::{self, I64, U64};
use vulkane::safe::DeviceFeatures;
use vulkane_hlsl_emit::Hlsl;
use vulkane_test_support::atomic_wide_kernel::{B, BLOCKS, SENTINEL, THREADS, atomic_wide_kernel};
use vulkane_test_support::{common, gpu, wide_kernel};

/// Columns 0..=4 of the shared wide kernel (the rest divide, which no text emitter lowers).
const COLUMNS: usize = 5;

/// `dxc` to SPIR-V words for `source` (entry `entry`) with `args`; `None` when `dxc` is absent (a failure
/// under `VULKANE_REQUIRE_DXC`). A compile failure fails the test with the source.
fn dxc_words(entry: &str, source: &str, args: &[&str]) -> Option<Vec<u32>> {
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.hlsl"), dir.path().join("k.spv"));
    std::fs::write(&src, source).unwrap();
    let out = Command::new("dxc")
        .args([
            "-T",
            "cs_6_2",
            "-E",
            entry,
            "-spirv",
            "-fspv-target-env=vulkan1.1",
        ])
        .args(args)
        .arg(&src)
        .arg("-Fo")
        .arg(&spv)
        .output();
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            assert!(
                std::env::var_os("VULKANE_REQUIRE_DXC").is_none(),
                "VULKANE_REQUIRE_DXC is set but `dxc` could not be run: {e}"
            );
            return None;
        }
    };
    assert!(
        out.status.success(),
        "dxc failed:\n{}\n--- source ---\n{source}",
        String::from_utf8_lossy(&out.stderr)
    );
    Some(
        std::fs::read(&spv)
            .unwrap()
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect(),
    )
}

/// `spirv-val --target-env vulkan1.1` over `words`; a rejection fails the test; absent: skipped unless required.
fn validate(words: &[u32], source: &str) {
    use std::io::Write;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let child = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            let _ = c.stdin.take().expect("piped stdin").write_all(&bytes);
            c.wait_with_output()
        });
    match child {
        Ok(o) => assert!(
            o.status.success(),
            "spirv-val rejected the module:\n{}\n{source}",
            String::from_utf8_lossy(&o.stderr)
        ),
        Err(e) => assert!(
            std::env::var_os("VULKANE_REQUIRE_SPIRV_VAL").is_none(),
            "VULKANE_REQUIRE_SPIRV_VAL is set but `spirv-val` could not be run: {e}"
        ),
    }
}

fn compile(k: &unpopped::kernel::KernelFn) -> Option<(String, Vec<u32>)> {
    let g = Hlsl.lower_kernel(k).expect("HLSL lowers the 64-bit kernel");
    let words = dxc_words(&g.name, &g.source, &[])?;
    validate(&words, &g.source);
    Some((g.name, words))
}

fn wide(ty: ElementKind) -> unpopped::kernel::KernelFn {
    let mut k = wide_kernel::wide_kernel(ty);
    // Three `Let`s, then one `Store` per column: keep the first five stores.
    k.body.0.truncate(3 + COLUMNS);
    k
}

fn values_on_device(ty: ElementKind, tag: &str) {
    common::require_serialization_lock();
    let features = DeviceFeatures::new().with_shader_int64();
    let Some(gpu) = gpu::Gpu::open_with(tag, Some((&features, "shaderInt64"))) else {
        return;
    };
    let Some((name, words)) = compile(&wide(ty)) else {
        return;
    };
    let threads = wide_kernel::THREADS as usize;
    let got = gpu.run_grid(&name, &words, threads * wide_kernel::K * 2, [1, 1, 1]);
    let want = wide_kernel::expected_words(ty == I64);
    for t in 0..threads {
        for k in 0..COLUMNS {
            let cell = (t * wide_kernel::K + k) * 2;
            assert_eq!(
                got[cell..cell + 2],
                want[cell..cell + 2],
                "thread {t} column {k} {ty:?}"
            );
        }
    }
}

#[test]
fn i64_values_match_on_a_device_through_hlsl() {
    values_on_device(I64, "hlsl_kernel_i64");
}

#[test]
fn u64_values_match_on_a_device_through_hlsl() {
    values_on_device(U64, "hlsl_kernel_u64");
}

#[test]
fn contended_64_bit_atomics_are_exact_on_a_device_through_hlsl() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int64()
        .with_shader_buffer_int64_atomics();
    let Some(gpu) = gpu::Gpu::open_with(
        "hlsl_kernel_atomic64",
        Some((&features, "shaderInt64 + shaderBufferInt64Atomics")),
    ) else {
        return;
    };
    let run = |racy: bool| -> Option<Vec<u64>> {
        let (name, words) = compile(&atomic_wide_kernel(I64, racy))?;
        let got = gpu.run_grid(&name, &words, 8, [BLOCKS, 1, 1]);
        Some(
            got.chunks(2)
                .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
                .collect(),
        )
    };
    let Some(got) = run(false) else {
        return;
    };
    let adds = u64::from(THREADS) * (B as u64 + 1);
    assert_eq!(
        got[0],
        SENTINEL.wrapping_add(adds),
        "lost or 32-bit updates"
    );
    assert_eq!(got[1], 1023 + (1 << 40), "signed maximum");
    assert!(got[2] > (1 << 33), "cas winner wrote {:#x}", got[2]);
    assert_eq!(
        got[3],
        SENTINEL.wrapping_add(1),
        "exactly one compare-exchange winner"
    );
    if let Some(racy) = run(true) {
        eprintln!(
            "hlsl kernel_atomic64 control: a plain 64-bit add left cell 0 at {:#x} of {:#x}",
            racy[0].wrapping_sub(SENTINEL),
            adds
        );
    }
}

/// Every op, with and without the old value (the statement forms differ), compiles at both dtypes;
/// a scalar parameter keeps the Slang decline.
#[test]
fn every_atomic_form_compiles_and_the_untaken_shapes_still_decline() {
    use unpopped::kernel::{AtomicOp, Param, Stmt};
    for ty in [I64, U64] {
        for op in [
            AtomicOp::Add,
            AtomicOp::Min,
            AtomicOp::Max,
            AtomicOp::And,
            AtomicOp::Or,
            AtomicOp::Xor,
            AtomicOp::Exchange,
        ] {
            for keep in [false, true] {
                let mut k = atomic_wide_kernel(ty, false);
                // Each kept old value gets a local of its own (a local is written once here).
                for s in &mut k.body.0 {
                    if let Stmt::AtomicRmw { op: o, old, .. } = s {
                        *o = op;
                        if keep {
                            let next = u32::try_from(k.locals.len()).expect("few locals");
                            k.locals.push(unpopped::kernel::LocalDecl::scalar(ty));
                            *old = Some(next);
                        }
                    }
                }
                let _ = compile(&k);
            }
        }
        let mut cas = atomic_wide_kernel(ty, false);
        cas.body.0.truncate(4);
        if let Some(Stmt::AtomicCas { old, .. }) = cas.body.0.last_mut() {
            *old = None;
        } else {
            panic!("the fourth statement is the compare-exchange");
        }
        let g = Hlsl.lower_kernel(&cas).expect("lowers");
        assert!(g.source.contains("InterlockedCompareStore"), "{}", g.source);
        let _ = compile(&cas);

        let mut scalar = atomic_wide_kernel(ty, false);
        scalar.params.push(Param::scalar("n", ty, 0));
        let err = Hlsl.lower_kernel(&scalar).expect_err("declined");
        assert!(format!("{err:?}").contains("slang"), "{err:?}");
    }
}

#[test]
fn shared_64_bit_atomics_are_exact_on_a_device_through_hlsl() {
    common::require_serialization_lock();
    let features = DeviceFeatures::new()
        .with_shader_int64()
        .with_shader_shared_int64_atomics();
    let Some(gpu) = gpu::Gpu::open_with(
        "hlsl_kernel_shared_atomic64",
        Some((&features, "shaderInt64 + shaderSharedInt64Atomics")),
    ) else {
        return; // skip already declared
    };
    use vulkane_test_support::atomic_shared_wide_kernel;
    let k = atomic_shared_wide_kernel::atomic_shared_wide_kernel(I64);
    let Some((name, words)) = compile(&k) else {
        return;
    };
    let cells = atomic_shared_wide_kernel::expected().len() * 2;
    let got = gpu.run_grid(
        &name,
        &words,
        cells,
        [atomic_shared_wide_kernel::BLOCKS, 1, 1],
    );
    let got: Vec<u64> = got
        .chunks(2)
        .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
        .collect();
    assert_eq!(got, atomic_shared_wide_kernel::expected());
}

/// A constant outside the `i64` range is refused, never written as a truncated literal; the same
/// kernel with a constant that fits lowers, so the constant is what is refused. The refusal's text is
/// Slang's (it declines `U64` first, and the fallback to this crate's dialect keeps that error).
#[test]
fn a_constant_outside_the_i64_range_is_refused_not_truncated() {
    use vulkane_test_support::wide_const_kernel::kernel;
    let too_big = i128::from(i64::MAX) + 1;
    if let Ok(g) = Hlsl.lower_kernel(&kernel(U64, too_big)) {
        panic!("{too_big} was lowered, so it was truncated:\n{}", g.source);
    }
    Hlsl.lower_kernel(&kernel(U64, i128::from(i64::MAX)))
        .expect("the control: a constant that fits lowers");
}
