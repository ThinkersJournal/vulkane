// SPDX-License-Identifier: MIT OR Apache-2.0
//! Device-run oracle for the MSL emitter on the hosted macOS job (`.github/workflows/metal-probe.yml`).
//!
//! Two tests share one case table, driven by `VULKANE_MSL_DEVICE_DIR`:
//! * `device_cases_are_written`: lowers each case and writes `<name>.metal` and `<name>.case` (entry, grid, block, the
//!   input buffers and the zero/sentinel-filled output buffer, as hex words) into the directory;
//! * `device_results_match_the_oracles`: after `.github/metal/run.swift` dispatched each case on the Metal device and wrote
//!   `<name>.out` (`simd N`, then `words ...` or `error ...`), checks every output with the SAME oracles the Vulkan device
//!   tests use (the shared kernels' `expected`, `float_kernel::same`, `half_kernel::same`), and the mutant/control cases
//!   must DIFFER from the oracle they would have matched.
//!
//! With the variable unset both tests only check that the table lowers (so a case that stops lowering fails everywhere).

use std::fmt::Write as _;
use std::path::PathBuf;

use unpopped::backend::Backend;
use unpopped::kernel::KernelFn;
use unpopped_vocab::ElementKind;
use vulkane_msl_emit::Msl;
use vulkane_test_support::{
    atomic_kernel, bf16_kernel, bitop_kernel, call_kernel, collective_kernel, div_kernel,
    float_collective_kernel, float_kernel, flow_kernel, grid_kernel, half_kernel, masked_kernel,
    narrow_kernel, paged_kernel, private_kernel, raw_kernel, reverse_kernel, subgroup_kernel,
    vector_kernel, wide_kernel,
};

const SENTINEL: u32 = 0xAAAA_AAAA;

/// What the device printed for one case.
struct Out {
    simd: u32,
    words: Vec<u32>,
}

type Check = Box<dyn Fn(&Out) -> Result<(), String>>;

struct Case {
    name: String,
    kernel: KernelFn,
    /// `None`: one threadgroup per `cells / block` of the 1-D output.
    grid: Option<[u32; 3]>,
    inputs: Vec<Vec<u32>>,
    out_cells: usize,
    check: Check,
}

fn eq_words(want: Vec<u32>) -> Check {
    Box::new(move |o| {
        if o.words == want {
            return Ok(());
        }
        let i = o
            .words
            .iter()
            .zip(&want)
            .position(|(g, w)| g != w)
            .unwrap_or(0);
        Err(format!(
            "first difference at cell {i}: got {:#010x} want {:#010x} ({} cells, {} wrong)",
            o.words.get(i).copied().unwrap_or(0),
            want.get(i).copied().unwrap_or(0),
            o.words.len(),
            o.words.iter().zip(&want).filter(|(g, w)| g != w).count()
        ))
    })
}

/// A mutant or control: the device output must NOT match what the correct kernel produces.
fn differs_from(c: Check) -> Check {
    Box::new(move |o| match c(o) {
        Ok(()) => Err(
            "the mutant/control matched the correct oracle: this device cannot tell them apart"
                .into(),
        ),
        Err(_) => Ok(()),
    })
}

fn float_cases(v: &mut Vec<Case>) {
    use float_kernel::Case as C;
    for (tag, case) in [
        ("muladd", C::MulAdd),
        ("max", C::Max),
        ("min", C::Min),
        ("floor", C::Floor),
    ] {
        let mut k = float_kernel::float_kernel(ElementKind::F32, case);
        k.name = "float_case".into();
        let (a, b, want) = float_kernel::data::<f32>(case);
        v.push(Case {
            name: format!("f32_{tag}"),
            kernel: k,
            grid: None,
            inputs: vec![a, b],
            out_cells: want.len(),
            check: Box::new(move |o| float_kernel::same(false, &o.words, &want)),
        });
        let mut k = float_kernel::float_kernel(ElementKind::F16, case);
        k.name = "float_case".into();
        let (a, b, want, mutant) = half_kernel::data(case);
        let (w2, cells) = (want.clone(), want.len());
        v.push(Case {
            name: format!("f16_{tag}"),
            kernel: k.clone(),
            grid: None,
            inputs: vec![a.clone(), b.clone()],
            out_cells: cells,
            check: Box::new(move |o| half_kernel::same(&o.words, &w2)),
        });
        // The case's mutant (fused, flushed, NaN-ignoring ...) must NOT be what the device computes.
        v.push(Case {
            name: format!("f16_{tag}_vs_mutant"),
            kernel: k,
            grid: None,
            inputs: vec![a, b],
            out_cells: cells,
            check: differs_from(Box::new(move |o| half_kernel::same(&o.words, &mutant))),
        });
        // Bf16 (ROADMAP 8p): the same shape through the bfloat16 oracle; compile-only until the device run.
        let mut k = float_kernel::float_kernel(ElementKind::Bf16, case);
        k.name = "float_case".into();
        let (a, b, want, mutant) = bf16_kernel::data(case);
        let (w2, cells) = (want.clone(), want.len());
        v.push(Case {
            name: format!("bf16_{tag}"),
            kernel: k.clone(),
            grid: None,
            inputs: vec![a.clone(), b.clone()],
            out_cells: cells,
            check: Box::new(move |o| bf16_kernel::same(&o.words, &w2)),
        });
        v.push(Case {
            name: format!("bf16_{tag}_vs_mutant"),
            kernel: k,
            grid: None,
            inputs: vec![a, b],
            out_cells: cells,
            check: differs_from(Box::new(move |o| bf16_kernel::same(&o.words, &mutant))),
        });
    }
}

/// Subnormal operands and results (the shared `float_kernel::PAIRS` never reach one). MSL 8.1 lets a device flush a
/// denormal to zero, so a case accepts the exact IEEE answer OR the flushed one, and says which the device gave
/// (`DEVICE note`): the measurement is the point, a wrong third value is the failure.
fn subnormal_cases(v: &mut Vec<Case>) {
    use float_kernel::Case as C;
    let mut k = float_kernel::float_kernel(ElementKind::F32, C::MulAdd);
    k.name = "float_case".into();
    let n = float_kernel::THREADS as usize;
    // `0x00000001` is the smallest f32 subnormal; times 0.5 it ties to zero, and zero plus the operand is the operand.
    v.push(Case {
        name: "f32_muladd_subnormal".into(),
        kernel: k,
        grid: None,
        inputs: vec![vec![0x0000_0001; n], vec![0.5f32.to_bits(); n]],
        out_cells: n,
        check: Box::new(move |o| {
            if o.words == vec![1; n] {
                eprintln!("DEVICE note f32 subnormals are PRESERVED");
                Ok(())
            } else if o.words == vec![0; n] {
                eprintln!("DEVICE note f32 subnormals are FLUSHED to zero (MSL 8.1 allows it)");
                Ok(())
            } else {
                Err(format!(
                    "neither exact (1) nor flushed (0): first cell {:#x}",
                    o.words[0]
                ))
            }
        }),
    });
    let mut k = float_kernel::float_kernel(ElementKind::Bf16, C::MulAdd);
    k.name = "float_case".into();
    let (a, b, exact, flushed) = bf16_kernel::data_subnormal();
    let cells = exact.len();
    v.push(Case {
        name: "bf16_muladd_subnormal".into(),
        kernel: k,
        grid: None,
        inputs: vec![a, b],
        out_cells: cells,
        check: Box::new(move |o| {
            if bf16_kernel::same(&o.words, &exact).is_ok() {
                eprintln!("DEVICE note bf16 subnormals are PRESERVED");
                Ok(())
            } else if bf16_kernel::same(&o.words, &flushed).is_ok() {
                eprintln!("DEVICE note bf16 subnormals are FLUSHED to zero (MSL 8.1 allows it)");
                Ok(())
            } else {
                Err("neither the exact nor the flushed bfloat16 result".into())
            }
        }),
    });
}

/// 64-bit integers (ROADMAP 8q): the shared wide kernel at `I64` and `U64` (every result crosses the 32-bit boundary).
fn wide_cases(v: &mut Vec<Case>) {
    use wide_kernel::expected_words;
    for (ty, tag, signed) in [
        (ElementKind::I64, "i64", true),
        (ElementKind::U64, "u64", false),
    ] {
        let mut k = wide_kernel::wide_kernel(ty);
        k.name = "wide_case".into();
        let (want, other) = (expected_words(signed), expected_words(!signed));
        let cells = want.len();
        v.push(Case {
            name: format!("wide_{tag}"),
            kernel: k.clone(),
            grid: Some([1, 1, 1]),
            inputs: vec![],
            out_cells: cells,
            check: eq_words(want),
        });
        // The other signedness' oracle (logical vs arithmetic shift, MIN / -1) must NOT be what the device computes.
        v.push(Case {
            name: format!("wide_{tag}_vs_other_signedness"),
            kernel: k,
            grid: Some([1, 1, 1]),
            inputs: vec![],
            out_cells: cells,
            check: differs_from(eq_words(other)),
        });
    }
}

/// 32-bit integer `Div` (the new total lowering): every pair of the shared dividends and divisors, with the rule's
/// corners (a zero divisor, signed `MIN / -1`), at `I32` and `U32`; the zero-divisor mutant (an unguarded `/`) must differ.
fn div_cases(v: &mut Vec<Case>) {
    for (ty, tag, signed) in [
        (ElementKind::I32, "i32", true),
        (ElementKind::U32, "u32", false),
    ] {
        let mut k = div_kernel::div_kernel(ty);
        k.name = "div_case".into();
        let (a, b) = div_kernel::inputs();
        let want: Vec<u32> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| div_kernel::expected(signed, x, y))
            .collect();
        let mutant: Vec<u32> = a
            .iter()
            .zip(&b)
            .zip(&want)
            .map(|((&x, &y), &w)| {
                if y == 0 {
                    div_kernel::unguarded_zero(x)
                } else {
                    w
                }
            })
            .collect();
        let n = want.len();
        v.push(Case {
            name: format!("div_{tag}"),
            kernel: k.clone(),
            grid: Some([1, 1, 1]),
            inputs: vec![a.clone(), b.clone()],
            out_cells: n,
            check: eq_words(want),
        });
        v.push(Case {
            name: format!("div_{tag}_vs_unguarded_zero_divisor"),
            kernel: k,
            grid: Some([1, 1, 1]),
            inputs: vec![a, b],
            out_cells: n,
            check: differs_from(eq_words(mutant)),
        });
    }
}

fn narrow_cases(v: &mut Vec<Case>) {
    use narrow_kernel::{THREADS, input_words, widened, widened_wrong, width, wrapped};
    for (elem, tag) in [
        (ElementKind::I8, "i8"),
        (ElementKind::U8, "u8"),
        (ElementKind::I16, "i16"),
        (ElementKind::U16, "u16"),
    ] {
        let mut k = narrow_kernel::widen_kernel(elem);
        k.name = "narrow_case".into();
        let want: Vec<u32> = (0..THREADS).map(|t| widened(elem, t)).collect();
        let wrong: Vec<u32> = (0..THREADS).map(|t| widened_wrong(elem, t)).collect();
        v.push(Case {
            name: format!("narrow_widen_{tag}"),
            kernel: k.clone(),
            grid: None,
            inputs: vec![input_words(elem, 256)],
            out_cells: 256,
            check: Box::new(move |o| {
                eq_words(want.clone())(&Out {
                    simd: 0,
                    words: o.words[..THREADS as usize].to_vec(),
                })
            }),
        });
        v.push(Case {
            name: format!("narrow_widen_{tag}_vs_wrong_extension"),
            kernel: k,
            grid: None,
            inputs: vec![input_words(elem, 256)],
            out_cells: 256,
            check: differs_from(Box::new(move |o| {
                eq_words(wrong.clone())(&Out {
                    simd: 0,
                    words: o.words[..THREADS as usize].to_vec(),
                })
            })),
        });
        let mut k = narrow_kernel::wrap_kernel(elem);
        k.name = "narrow_case".into();
        let w = width(elem);
        v.push(Case {
            name: format!("narrow_wrap_{tag}"),
            kernel: k,
            grid: None,
            inputs: vec![input_words(elem, 256)],
            out_cells: 256,
            check: Box::new(move |o| {
                let bytes: Vec<u8> = o.words.iter().flat_map(|x| x.to_le_bytes()).collect();
                for t in 0..THREADS as usize {
                    let mut raw = [0u8; 4];
                    raw[..w].copy_from_slice(&bytes[t * w..t * w + w]);
                    let (g, e) = (u32::from_le_bytes(raw), wrapped(elem, t as u32));
                    if g != e {
                        return Err(format!("t={t}: got {g:#x} want {e:#x}"));
                    }
                }
                Ok(())
            }),
        });
    }
}

/// The device-call modules (ROADMAP 8g), by case name: lowered with `lower_module`, not `lower_kernel`.
fn module_of(name: &str) -> Option<unpopped::kernel::Module> {
    match name {
        "calls_two_deep" => Some(call_kernel::module()),
        "calls_buffers" => Some(call_kernel::buffer_module()),
        "calls_tuple" => Some(call_kernel::tuple_module()),
        "calls_struct" => Some(call_kernel::struct_module()),
        "calls_atomic_buffers" => Some(call_kernel::buffer_atomic_module()),
        _ => None,
    }
}

fn call_cases(v: &mut Vec<Case>) {
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    let two: Vec<u32> = (0..256)
        .map(|t| if t < 100 { t } else { t + t + 100 })
        .collect();
    let buffers: Vec<u32> = a.iter().map(|x| x + 2).collect();
    for (name, inputs, want) in [
        (
            "calls_atomic_buffers",
            vec![a.clone(), vec![0u32; 256]],
            a.iter().map(|x| x + 22).collect(),
        ),
        ("calls_two_deep", vec![vec![0u32; 256]], two),
        ("calls_buffers", vec![a, vec![0u32; 256]], buffers),
        (
            "calls_tuple",
            vec![vec![0u32; 256]],
            (0..256).map(call_kernel::tuple_want).collect(),
        ),
        (
            "calls_struct",
            vec![vec![0u32; 256]],
            (0..256).map(call_kernel::struct_want).collect(),
        ),
    ] {
        let mut m = module_of(name).expect("a module case");
        v.push(Case {
            name: name.into(),
            kernel: m.fns.swap_remove(0),
            grid: Some([1, 1, 1]),
            inputs,
            out_cells: 256,
            check: eq_words(want),
        });
    }
}

/// Every lane of the native integer vectors.
fn int_vector_cases(v: &mut Vec<Case>) {
    for (elem, tag) in [(ElementKind::I32, "i32"), (ElementKind::U32, "u32")] {
        for lanes in [2u8, 4] {
            for store in 0..lanes {
                let mut k = vector_kernel::int_vector_kernel(elem, lanes, store);
                k.name = "vector_case".into();
                let (a, b, want) = vector_kernel::int_data(elem, lanes, store);
                v.push(Case {
                    name: format!("int_vector_{tag}_{lanes}_lane{store}"),
                    kernel: k,
                    grid: None,
                    out_cells: want.len(),
                    inputs: vec![a, b],
                    check: eq_words(want),
                });
            }
        }
    }
}

/// Every lane of the native `float2` and `float4` kernels.
fn float_vector_cases(v: &mut Vec<Case>) {
    for lanes in [2u8, 4] {
        for store in 0..lanes {
            let mut k = vector_kernel::arith_kernel(lanes, store);
            k.name = "vector_case".into();
            let (a, b, want) = vector_kernel::arith_data(lanes, store);
            v.push(Case {
                name: format!("float_vector_{lanes}_lane{store}"),
                kernel: k,
                grid: None,
                out_cells: want.len(),
                inputs: vec![a, b],
                check: Box::new(move |o| vector_kernel::same_or_flushed(&o.words, &want)),
            });
        }
    }
}

/// Every lane of the native float `Min` and `Max` kernels.
fn float_vector_minmax_cases(v: &mut Vec<Case>) {
    for (is_max, tag) in [(false, "min"), (true, "max")] {
        for lanes in [2u8, 4] {
            for store in 0..lanes {
                let mut k = vector_kernel::minmax_kernel(lanes, store, is_max);
                k.name = "vector_case".into();
                let (a, b, want) = vector_kernel::minmax_data(lanes, store, is_max);
                v.push(Case {
                    name: format!("float_vector_{tag}_{lanes}_lane{store}"),
                    kernel: k,
                    grid: None,
                    out_cells: want.len(),
                    inputs: vec![a, b],
                    check: Box::new(move |o| vector_kernel::same_or_flushed(&o.words, &want)),
                });
            }
        }
    }
}

/// `Fma`, scalar and packed (ROADMAP 8e). With `a = 1 + 2^-k` and `c = -(1 + 2^(1-k))`, `a * a + c` is `2^-2k` rounded
/// once and `0` when the product is rounded first; `k` is 12 for `F32` and 6 for `F16`, and the result is normal.
fn fma_cases(v: &mut Vec<Case>) {
    let halves = |h: u32| h | (h << 16);
    for (elem, tag, a, c, want) in [
        (
            ElementKind::F32,
            "f32",
            0x3f80_0800,
            0xbf80_1000,
            2f32.powi(-24).to_bits(),
        ),
        (
            ElementKind::F16,
            "f16",
            halves(0x3c10),
            halves(0xbc20),
            halves(3 << 10),
        ),
    ] {
        for lanes in [1u8, 2, 4] {
            for store in 0..lanes {
                let mut k = vector_kernel::typed_fma_kernel(elem, lanes, store);
                k.name = "vector_case".into();
                v.push(Case {
                    name: format!("fma_{tag}_{lanes}_lane{store}"),
                    kernel: k,
                    grid: None,
                    inputs: vec![vec![a; 512], vec![c; 512]],
                    out_cells: 256,
                    check: Box::new(move |o| {
                        if o.words[..2] == [want; 2] {
                            Ok(())
                        } else {
                            Err(format!("got {:x?} want {want:#x} twice", &o.words[..2]))
                        }
                    }),
                });
            }
        }
    }
}

/// `Popc` and `Brev` at `I32` and `U32` over zero, all ones, the signed extremes and every single bit. Each
/// mutant is a near miss that must differ: zeros counted for ones, bytes reversed for bits.
fn bit_cases(v: &mut Vec<Case>) {
    for (op_name, op) in bitop_kernel::LOWERED {
        for (ty, tag) in [(ElementKind::I32, "i32"), (ElementKind::U32, "u32")] {
            let data = bitop_kernel::data();
            let want = data
                .iter()
                .map(|&x| bitop_kernel::expected(op, x))
                .collect();
            let mutant = data
                .iter()
                .map(|&x| match op_name {
                    "Popc" => x.count_zeros(),
                    _ => x.swap_bytes(),
                })
                .collect();
            let name = format!("bit_{}_{tag}", op_name.to_lowercase());
            for (name, check) in [
                (name.clone(), eq_words(want)),
                (format!("{name}_vs_mutant"), differs_from(eq_words(mutant))),
            ] {
                v.push(Case {
                    name,
                    kernel: bitop_kernel::kernel(op, ty),
                    grid: Some([1, 1, 1]),
                    inputs: vec![data.clone()],
                    out_cells: data.len(),
                    check,
                });
            }
        }
    }
}

/// Row 8h: type puns. `U32` storage read and written as `I32`, `F32` storage as `U32` and the reverse: the bits must
/// arrive unchanged. Each mutant is the same words in the wrong order.
fn pun_cases(v: &mut Vec<Case>) {
    use unpopped_vocab::ElementKind::{F32, U32};
    let high: Vec<u32> = (0..raw_kernel::THREADS)
        .map(|t| raw_kernel::expected(t) | 0x8000_0000)
        .collect();
    let mut all = vec![(
        "punned_places".to_string(),
        raw_kernel::punned(),
        raw_kernel::punned_data(),
        high,
    )];
    for (name, storage, access) in [("float_as_uint", F32, U32), ("uint_as_float", U32, F32)] {
        all.push((
            name.to_string(),
            raw_kernel::float_copy(storage, access),
            raw_kernel::float_data(),
            raw_kernel::float_data(),
        ));
    }
    for (name, kernel, input, want) in all {
        let mutant: Vec<u32> = want.iter().rev().copied().collect();
        let out_cells = want.len();
        for (name, check) in [
            (name.clone(), eq_words(want)),
            (format!("{name}_vs_mutant"), differs_from(eq_words(mutant))),
        ] {
            v.push(Case {
                name,
                kernel: kernel.clone(),
                grid: Some([1, 1, 1]),
                inputs: vec![input.clone()],
                out_cells,
                check,
            });
        }
    }
}

/// Row 8h: the paged gather (a `U64` element index through a page table) and the byte-addressed places. Each mutant
/// is the near miss: a gather that skips the table, and a kernel that never reads its mirror thread's cell.
fn indirection_cases(v: &mut Vec<Case>) {
    let paged: Vec<u32> = (0..paged_kernel::THREADS)
        .map(paged_kernel::expected)
        .collect();
    let mirrored: Vec<u32> = (0..raw_kernel::THREADS).map(raw_kernel::expected).collect();
    let unmirrored: Vec<u32> = mirrored.iter().rev().copied().collect();
    for (name, kernel, inputs, want, mutant) in [
        (
            "paged_gather",
            paged_kernel::paged_kernel(),
            vec![paged_kernel::table(), paged_kernel::data()],
            paged,
            paged_kernel::data(),
        ),
        (
            "raw_places",
            raw_kernel::raw_kernel(),
            vec![raw_kernel::data()],
            mirrored,
            unmirrored,
        ),
    ] {
        let out_cells = want.len();
        for (name, check) in [
            (name.to_string(), eq_words(want)),
            (format!("{name}_vs_mutant"), differs_from(eq_words(mutant))),
        ] {
            v.push(Case {
                name,
                kernel: kernel.clone(),
                grid: Some([1, 1, 1]),
                inputs: inputs.clone(),
                out_cells,
                check,
            });
        }
    }
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    indirection_cases(&mut v);
    pun_cases(&mut v);
    bit_cases(&mut v);
    fma_cases(&mut v);
    call_cases(&mut v);
    float_vector_cases(&mut v);
    float_vector_minmax_cases(&mut v);
    int_vector_cases(&mut v);
    let n = 64u32;
    let input: Vec<u32> = (0..n).map(|i| i * 7 + 1).collect();
    let want: Vec<u32> = input.iter().rev().copied().collect();
    v.push(Case {
        name: "reverse".into(),
        kernel: reverse_kernel::reverse(n, true, reverse_kernel::SharedLen::Static),
        grid: Some([1, 1, 1]),
        inputs: vec![input],
        out_cells: n as usize,
        check: eq_words(want),
    });
    let pin: Vec<u32> = (0..n).map(|t| (t * 5 + 1) % 4).collect();
    let pwant: Vec<u32> = (0..n).map(|t| t + 10 * pin[t as usize]).collect();
    v.push(Case {
        name: "private_index".into(),
        kernel: private_kernel::private_index(n, unpopped::exec::MemorySpace::Private),
        grid: Some([1, 1, 1]),
        inputs: vec![pin],
        out_cells: n as usize,
        check: eq_words(pwant),
    });
    v.push(Case {
        name: "masked".into(),
        kernel: masked_kernel::masked_kernel(),
        grid: Some([1, 1, 1]),
        inputs: vec![masked_kernel::input()],
        out_cells: masked_kernel::THREADS as usize,
        check: eq_words(
            (0..masked_kernel::THREADS)
                .map(masked_kernel::expected)
                .collect(),
        ),
    });
    let nx = (grid_kernel::BLOCK[0] * grid_kernel::GRID[0]) as usize;
    let ny = (grid_kernel::BLOCK[1] * grid_kernel::GRID[1]) as usize;
    v.push(Case {
        name: "grid".into(),
        kernel: grid_kernel::grid_kernel(),
        grid: Some(grid_kernel::GRID),
        inputs: vec![],
        out_cells: grid_kernel::cells(),
        check: eq_words(
            (0..grid_kernel::cells())
                .map(|i| {
                    grid_kernel::expected(
                        (i % nx) as u32,
                        ((i / nx) % ny) as u32,
                        (i / (nx * ny)) as u32,
                    )
                })
                .collect(),
        ),
    });
    let flow_want: Vec<u32> = (0..256)
        .map(|t| flow_kernel::expected(t).unwrap_or(SENTINEL))
        .collect();
    v.push(Case {
        name: "flow".into(),
        kernel: flow_kernel::flow_kernel(),
        grid: None,
        inputs: vec![vec![0u32; 256]],
        out_cells: 256,
        check: eq_words(flow_want),
    });
    for racy in [false, true] {
        let total = SENTINEL.wrapping_add(atomic_kernel::THREADS);
        let ok: Check = Box::new(move |o| {
            if o.words[0] == total {
                Ok(())
            } else {
                Err(format!(
                    "lost updates: got {:#x} want {total:#x}",
                    o.words[0]
                ))
            }
        });
        v.push(Case {
            name: if racy {
                "atomic_racy_vs_exact_sum"
            } else {
                "atomic"
            }
            .into(),
            kernel: atomic_kernel::atomic_kernel(racy),
            grid: Some([atomic_kernel::BLOCKS, 1, 1]),
            inputs: vec![],
            out_cells: 4,
            check: if racy { differs_from(ok) } else { ok },
        });
    }
    v.push(Case {
        name: "subgroup".into(),
        kernel: subgroup_kernel::subgroup_kernel(1, 128),
        grid: Some([1, 1, 1]),
        inputs: vec![],
        out_cells: subgroup_kernel::BLOCK as usize,
        check: Box::new(|o| {
            let want: Vec<u32> = (0..subgroup_kernel::BLOCK)
                .map(|t| subgroup_kernel::expected(t, o.simd))
                .collect();
            eq_words(want)(o)
        }),
    });
    float_cases(&mut v);
    subnormal_cases(&mut v);
    narrow_cases(&mut v);
    wide_cases(&mut v);
    div_cases(&mut v);
    // Board 506 A subgroup collectives (integer kernels), run on the device and checked against Unpopped's CPU oracle at the launch's
    // stated subgroup size. Ruled 2026-11-26 (board 506 A).
    for (name, kind) in collective_kernel::kinds() {
        let want = collective_kernel::expected(&kind).unwrap_or_else(|e| panic!("{name}: {e}"));
        v.push(Case {
            name: format!("collective_{name}"),
            kernel: collective_kernel::kernel(kind),
            grid: Some([1, 1, 1]),
            inputs: vec![collective_kernel::input()],
            out_cells: collective_kernel::BLOCK as usize,
            check: Box::new(move |o| {
                if o.simd != collective_kernel::SUBGROUP {
                    return Err(format!(
                        "the device ran subgroups of {} lanes, not the launch's stated {}: the case does not apply",
                        o.simd,
                        collective_kernel::SUBGROUP
                    ));
                }
                eq_words(want.clone())(o)
            }),
        });
    }

    // Board 506 A float ruling (pm-kernels 2026-11-27): F32 Sum, Max and Min, over eight subgroups with NaN in the first, last and a middle
    // lane, all NaN, NaN with +inf, NaN with both infinities, and signed zeros. Max and Min are exact-byte and must propagate NaN
    // (KISS-OPS-6.11-0002; the +-0 cells are excluded: unpinned); Sum is compared under OUR tolerance, not a KISS bound. Measured on the
    // hosted paravirtual device only; safe math; fast-math not measured.
    for (name, kind) in float_collective_kernel::kinds() {
        v.push(Case {
            name: format!("float_collective_{name}"),
            kernel: float_collective_kernel::kernel(kind.clone()),
            grid: Some([1, 1, 1]),
            inputs: vec![float_collective_kernel::input()],
            out_cells: float_collective_kernel::BLOCK as usize,
            check: Box::new(move |o| {
                if o.simd != float_collective_kernel::SUBGROUP {
                    return Err(format!(
                        "the device ran subgroups of {} lanes, not the launch's stated {}: the case does not apply",
                        o.simd,
                        float_collective_kernel::SUBGROUP
                    ));
                }
                float_collective_kernel::check(&kind, &o.words)
            }),
        });
    }
    v
}

/// A hand-written MSL case: not emitted, so the device can answer a question about the language itself (here: what Metal
/// permits for a 64-bit atomic, per the specification) before the emitter spells it.
struct RawCase {
    name: &'static str,
    source: String,
    entry: &'static str,
    /// Input buffers (hex words), bound before the output buffer; empty for a case that makes its own data.
    inputs: Vec<Vec<u32>>,
    block: [u32; 3],
    grid: [u32; 3],
    out_cells: usize,
    /// A pipeline the device cannot create is recorded as UNMEASURED-ON-HARDWARE (with the error), not a failure: the
    /// question is whether this device can run it at all. If it runs, `check` still decides.
    refusal_is_a_note: bool,
    check: Check,
}

/// The 64-bit atomic modify functions exactly as MSL 4.1 section 6.16.4.6 gives them: `atomic_max_explicit` and
/// `atomic_min_explicit` (no `fetch`; they return void) on `device atomic_ulong*` with `memory_order_relaxed`.
fn raw_cases() -> Vec<RawCase> {
    let fill = 0xAAAA_AAAA_AAAA_AAAAu64;
    let max_base = 0xBBBB_BBBB_0000_0000u64;
    let mut v = vec![RawCase {
        name: "raw_atomic_ulong_max_min",
        source: String::from("// Hand-written (not emitted): MSL 4.1 6.16.4.6 atomic modify functions on atomic_ulong.
#include <metal_stdlib>
using namespace metal;
// threadsPerThreadgroup: 64 x 1 x 1
kernel void au_minmax(
    device atomic_ulong* b0 [[buffer(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    ulong g = (ulong)(gid.x * 64u + tid.x);
    atomic_max_explicit(&b0[0], 0xBBBBBBBB00000000ul + g, memory_order_relaxed);
    atomic_min_explicit(&b0[1], (g + 1ul) + 8589934592ul, memory_order_relaxed);
}
"),
        inputs: vec![],
        entry: "au_minmax",
        block: [64, 1, 1],
        grid: [16, 1, 1],
        out_cells: 4,
        refusal_is_a_note: true,
        check: Box::new(move |o| {
            let c: Vec<u64> = o
                .words
                .chunks(2)
                .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
                .collect();
            // Unsigned max over 1024 threads of `max_base + g` (above the fill) ends at `max_base + 1023`; the min of
            // `g + 1 + 2^33` ends at `1 + 2^33` (below the fill). Either alone left at the fill is a no-op atomic.
            if c[0] != max_base + 1023 {
                return Err(format!("max cell: got {:#x} want {:#x} (fill {fill:#x})", c[0], max_base + 1023));
            }
            if c[1] != (1u64 << 33) + 1 {
                return Err(format!("min cell: got {:#x} want {:#x}", c[1], (1u64 << 33) + 1));
            }
            Ok(())
        }),
    },
    ];
    v.push(float_collective_measure());
    v.extend(float_collective_mutants());
    v
}

/// The vacuity mutants of the float Max case: the SAME lowered kernel with the NaN wrapper damaged, each of which the comparator must
/// REJECT BY VALUE on the device (the case passes only if it does): (1) the select removed (a bare `simd_max`, which ignores a NaN lane,
/// measured on #189); (2) the indicator sum removed (a per-lane indicator: only a NaN lane itself would answer NaN); (3) `> 0.0f`
/// miscounted as `> 1.0f` (a single NaN in a subgroup is not seen).
fn float_collective_mutants() -> Vec<RawCase> {
    let kind = unpopped::kernel::CollectiveKind::Reduce(unpopped::ir::ReduceOp::Max);
    let g = Msl
        .lower_kernel(&float_collective_kernel::kernel(kind.clone()))
        .expect("the float Max kernel lowers");
    let good = "select(simd_max(l0), NAN, simd_sum(isnan(l0) ? 1.0f : 0.0f) > 0.0f)";
    assert!(g.source.contains(good), "{}", g.source);
    let mutants = [
        ("raw_float_collective_max_vs_no_nan_select", "simd_max(l0)"),
        (
            "raw_float_collective_max_vs_no_indicator_sum",
            "select(simd_max(l0), NAN, (isnan(l0) ? 1.0f : 0.0f) > 0.0f)",
        ),
        (
            "raw_float_collective_max_vs_miscount",
            "select(simd_max(l0), NAN, simd_sum(isnan(l0) ? 1.0f : 0.0f) > 1.0f)",
        ),
    ];
    mutants
        .into_iter()
        .map(|(name, bad)| {
            let source = g.source.replace(good, bad);
            assert_ne!(source, g.source, "{name}: the mutation did not apply");
            let kind = kind.clone();
            RawCase {
                name,
                source,
                entry: "fcollective",
                inputs: vec![float_collective_kernel::input()],
                block: [float_collective_kernel::BLOCK, 1, 1],
                grid: [1, 1, 1],
                out_cells: float_collective_kernel::BLOCK as usize,
                refusal_is_a_note: false,
                check: Box::new(
                    move |o| match float_collective_kernel::check(&kind, &o.words) {
                        Err(_) => Ok(()),
                        Ok(()) => Err(
                            "the mutant was NOT rejected: the comparator does not discriminate"
                                .to_string(),
                        ),
                    },
                ),
            }
        })
        .collect()
}

/// The scenarios of the float-collective MEASURE-ONLY probe: per lane `l` of one 32-lane subgroup, the bit pattern each of
/// `simd_sum`, `simd_max` and `simd_min` is given. Scenario 0 is the harness control (all ones: sum 32, max 1, min 1). The rest
/// ask what the device does with NaN (first, middle, last lane), infinities, signed zeros (which one is returned when both occur,
/// and does the position matter) and a sum whose result depends on the order of addition.
const FLOAT_SCENARIOS: [&str; 12] = [
    "all 1.0 (control)",
    "lane 7 NaN, others lane+1",
    "lane 0 NaN, others 5.0",
    "lane 31 NaN, others 5.0",
    "lane 3 +inf, lane 9 -inf, others 1.0",
    "lane 3 +inf, others 1.0",
    "all -0.0 except lane 5 = +0.0",
    "all +0.0 except lane 5 = -0.0",
    "all -0.0",
    "lane 0 = +0.0, lane 1 = -0.0, others -inf (max/min of zeros)",
    "lane 0 = 1e8, lane 1 = -1e8, others 1.0 (order of addition)",
    "lane 0 = -1e8, lane 1 = 1e8, others 1.0 (order of addition, swapped)",
];

/// Float subgroup collectives on the device, MEASURE ONLY (pm-kernels 2026-11-27: no lowering until the NaN, infinity and
/// signed-zero behaviour of `simd_sum`, `simd_max` and `simd_min` is measured and KISS states a rule for a float reduction). Not emitted:
/// hand-written with `math_mode(safe)` as the float emitter writes. The check never fails on a value; it prints every
/// result (`MEASURED ...`, run with `--nocapture`) and fails only if the harness control (scenario 0) is wrong.
fn float_collective_measure() -> RawCase {
    RawCase {
        name: "raw_float_collective_measure",
        source: String::from("// Hand-written (not emitted): float simd_sum / simd_max / simd_min, measure only.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
// threadsPerThreadgroup: 32 x 1 x 1
static uint pat(uint s, uint l) {
    uint one = 0x3F800000u, nan = 0x7FC00000u, pinf = 0x7F800000u, ninf = 0xFF800000u, pz = 0u, nz = 0x80000000u;
    switch (s) {
        case 0: return one;
        case 1: return l == 7u ? nan : as_type<uint>((float)(l + 1u));
        case 2: return l == 0u ? nan : as_type<uint>(5.0f);
        case 3: return l == 31u ? nan : as_type<uint>(5.0f);
        case 4: return l == 3u ? pinf : (l == 9u ? ninf : one);
        case 5: return l == 3u ? pinf : one;
        case 6: return l == 5u ? pz : nz;
        case 7: return l == 5u ? nz : pz;
        case 8: return nz;
        case 9: return l == 0u ? pz : (l == 1u ? nz : ninf);
        case 10: return l == 0u ? as_type<uint>(1.0e8f) : (l == 1u ? as_type<uint>(-1.0e8f) : one);
        default: return l == 0u ? as_type<uint>(-1.0e8f) : (l == 1u ? as_type<uint>(1.0e8f) : one);
    }
}
kernel void fcoll(
    device uint* b0 [[buffer(0)]],
    uint3 tid [[thread_position_in_threadgroup]])
{
    for (uint s = 0u; s < 12u; ++s) {
        float v = as_type<float>(pat(s, tid.x));
        float a = simd_sum(v);
        float mx = simd_max(v);
        float mn = simd_min(v);
        if (tid.x == 0u) {
            b0[s * 3u] = as_type<uint>(a);
            b0[s * 3u + 1u] = as_type<uint>(mx);
            b0[s * 3u + 2u] = as_type<uint>(mn);
        }
    }
}
"),
        inputs: vec![],
        entry: "fcoll",
        block: [32, 1, 1],
        grid: [1, 1, 1],
        out_cells: 36,
        refusal_is_a_note: true,
        check: Box::new(|o| {
            let f = |w: u32| format!("{:#010x} ({})", w, f32::from_bits(w));
            for (s, label) in FLOAT_SCENARIOS.iter().enumerate() {
                println!(
                    "MEASURED float_collective s{s} [{label}] simd={}: sum={} max={} min={}",
                    o.simd,
                    f(o.words[s * 3]),
                    f(o.words[s * 3 + 1]),
                    f(o.words[s * 3 + 2])
                );
            }
            let want = [32.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()];
            if o.simd != 32 || o.words[..3] != want {
                return Err(format!(
                    "harness control (all ones) is wrong: simd {} got {:?} want {:?}",
                    o.simd,
                    &o.words[..3],
                    want
                ));
            }
            Ok(())
        }),
    }
}

fn block_of(src: &str) -> [u32; 3] {
    let line = src
        .lines()
        .find_map(|l| l.strip_prefix("// threadsPerThreadgroup: "))
        .expect("the emitted source names its threadgroup size");
    let d: Vec<u32> = line
        .split(" x ")
        .map(|x| x.trim().parse().expect("a dimension"))
        .collect();
    [d[0], d[1], d[2]]
}

fn hex(words: &[u32]) -> String {
    words
        .iter()
        .map(|w| format!("{w:08x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn device_cases_are_written() {
    let dir = std::env::var_os("VULKANE_MSL_DEVICE_DIR").map(PathBuf::from);
    let mut names = Vec::new();
    for c in cases() {
        let g = module_of(&c.name)
            .map_or_else(
                || Msl.lower_kernel(&c.kernel),
                |m| vulkane_msl_emit::lower_module(&m, 0),
            )
            .unwrap_or_else(|e| panic!("{}: {e:?}", c.name));
        let block = block_of(&g.source);
        let grid = c
            .grid
            .unwrap_or([(c.out_cells as u32).div_ceil(block[0]), 1, 1]);
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join(format!("{}.metal", c.name)), &g.source).unwrap();
            let mut s = String::new();
            let _ = writeln!(s, "entry {}", g.name);
            let _ = writeln!(s, "grid {} {} {}", grid[0], grid[1], grid[2]);
            let _ = writeln!(s, "block {} {} {}", block[0], block[1], block[2]);
            for i in &c.inputs {
                let _ = writeln!(s, "buf {}", hex(i));
            }
            let _ = writeln!(s, "buf {}", hex(&vec![SENTINEL; c.out_cells]));
            std::fs::write(d.join(format!("{}.case", c.name)), s).unwrap();
        }
        names.push(c.name);
    }
    for r in raw_cases() {
        if let Some(d) = &dir {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join(format!("{}.metal", r.name)), &r.source).unwrap();
            let mut s = String::new();
            let _ = writeln!(s, "entry {}", r.entry);
            let _ = writeln!(s, "grid {} {} {}", r.grid[0], r.grid[1], r.grid[2]);
            let _ = writeln!(s, "block {} {} {}", r.block[0], r.block[1], r.block[2]);
            for i in &r.inputs {
                let _ = writeln!(s, "buf {}", hex(i));
            }
            let _ = writeln!(s, "buf {}", hex(&vec![SENTINEL; r.out_cells]));
            std::fs::write(d.join(format!("{}.case", r.name)), s).unwrap();
        }
        names.push(r.name.to_string());
    }
    assert!(names.len() >= 25, "{} cases: {names:?}", names.len());
    if let Some(d) = &dir {
        std::fs::write(d.join("CASES.txt"), names.join("\n") + "\n").unwrap();
    }
}

#[test]
fn device_results_match_the_oracles() {
    let Some(dir) = std::env::var_os("VULKANE_MSL_DEVICE_DIR").map(PathBuf::from) else {
        return;
    };
    if !dir.join("RAN").exists() {
        return; // the writing step ran, the device step has not (a plain local run)
    }
    let (mut bad, mut n) = (Vec::new(), 0);
    let all = cases()
        .into_iter()
        .map(|c| (c.name, c.out_cells, c.check, false))
        .chain(raw_cases().into_iter().map(|r| {
            (
                r.name.to_string(),
                r.out_cells,
                r.check,
                r.refusal_is_a_note,
            )
        }));
    for (name, out_cells, check, refusal_is_a_note) in all {
        n += 1;
        let text = std::fs::read_to_string(dir.join(format!("{name}.out")))
            .unwrap_or_else(|e| format!("error no .out file: {e}"));
        let mut simd = 0;
        let mut words = None;
        let mut err = None;
        for l in text.lines() {
            if let Some(r) = l.strip_prefix("simd ") {
                simd = r.trim().parse().unwrap_or(0);
            } else if let Some(r) = l.strip_prefix("words") {
                words = Some(
                    r.split_whitespace()
                        .map(|h| u32::from_str_radix(h, 16).unwrap())
                        .collect::<Vec<u32>>(),
                );
            } else if l.starts_with("error") {
                err = Some(l.to_string());
            }
        }
        let r = match (words, err) {
            (Some(words), _) if words.len() == out_cells => (check)(&Out { simd, words }),
            (_, Some(e)) if refusal_is_a_note && e.contains("makeComputePipelineState") => {
                eprintln!("DEVICE note UNMEASURED-ON-HARDWARE {name}: {e}");
                Ok(())
            }
            (_, Some(e)) => Err(e),
            _ => Err(format!("no usable output: {text}")),
        };
        match r {
            Ok(()) => eprintln!("DEVICE ok    {}", name),
            Err(e) => {
                eprintln!("DEVICE FAIL  {}: {e}", name);
                bad.push(name);
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {n} device cases failed: {bad:?}",
        bad.len()
    );
}
