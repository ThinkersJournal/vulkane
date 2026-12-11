// SPDX-License-Identifier: MIT OR Apache-2.0
//! The row 9h `Print` kernels: one thread that prints and then stores. The reference text is what unpopped's CPU
//! oracle records.

use std::process::Command;

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, PrintPart, Stmt};
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::oracle::{Printed, TypedBuffer, capture_prints};
use unpopped_vocab::ElementKind::{self, F32, I32};

use crate::{common, gpu};

/// The cells of each buffer: one workgroup of the device harness.
const CELLS: usize = 64;

fn kernel(compute: ElementKind, locals: Vec<LocalDecl>, body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "printing",
        compute,
        vec![
            Param::buffer("unused", compute, BufferRole::Read, Some(1)),
            Param::buffer("out", compute, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k
}

fn text(t: &str) -> PrintPart {
    PrintPart::Text(t.to_owned())
}

fn store(value: E) -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 1,
            coords: vec![E::ConstInt(0, I32)],
        },
        value,
    }
}

/// An `I32` kernel: text with `%`, a quote and a backslash, a signed and an unsigned value, and a `Print` inside an
/// `If`.
pub fn int_kernel() -> KernelFn {
    kernel(
        I32,
        vec![LocalDecl::scalar(I32)],
        vec![
            Stmt::Let {
                local: 0,
                init: E::ConstInt(-7, I32),
            },
            Stmt::Print {
                parts: vec![
                    text("at 100% \"q\" \\ i="),
                    PrintPart::Value(E::Local(0)),
                    text(" u="),
                    PrintPart::Value(E::Exec(ExecId::BlockDim(0))),
                    text("\n"),
                ],
            },
            Stmt::If {
                cond: E::ConstInt(1, I32),
                then: Block(vec![Stmt::Print {
                    parts: vec![text("inside\n")],
                }]),
                els: Block(vec![]),
            },
            store(E::ConstInt(42, I32)),
        ],
    )
}

/// An `F32` kernel that prints a float.
pub fn float_kernel() -> KernelFn {
    kernel(
        F32,
        vec![LocalDecl::scalar(F32)],
        vec![
            Stmt::Let {
                local: 0,
                init: E::Const(-2.5),
            },
            Stmt::Print {
                parts: vec![text("f="), PrintPart::Value(E::Local(0)), text("\n")],
            },
            store(E::Local(0)),
        ],
    )
}

/// The text the oracle's records spell. The values of these kernels print the same in Rust and in `printf`.
pub fn expected_text(k: &KernelFn) -> String {
    let len = CELLS as i64;
    let buffer = || {
        KernelArg::Buffer(if k.compute == F32 {
            TypedBuffer::from_f32(&[len], &[0.0; CELLS])
        } else {
            TypedBuffer::from_i32(&[len], &[0; CELLS])
        })
    };
    let mut args = [buffer(), buffer()];
    let (ran, records) = capture_prints(|| run_launch(k, &mut args));
    ran.expect("the oracle runs the kernel");
    records
        .into_iter()
        .flatten()
        .map(|part| match part {
            Printed::Text(t) => t,
            Printed::Int(i) => i.to_string(),
            Printed::Float(f) => f.to_string(),
            other => panic!("an unknown record part: {other:?}"),
        })
        .collect()
}

/// Set in the child process that runs the modules with the validation layer's debug printf on.
const CHILD: &str = "VULKANE_PRINT_CHILD";
/// What the child writes once every module has run.
const RAN: &str = "every printing module ran";

/// Run each `(entry, words, expected text)` on a device and compare what it prints.
///
/// The layer writes to the process's own standard output, so the test runs itself again, as `test`, and reads the
/// child's. Without the validation layer the modules still run, and the text is reported as not checked.
pub fn run_and_compare(test: &str, tag: &str, modules: &[(String, Vec<u32>, String)]) {
    if std::env::var_os(CHILD).is_some() {
        let Some(gpu) = gpu::Gpu::open(tag) else {
            return; // skip already declared
        };
        let zeros = vec![0u32; CELLS];
        for (entry, words, _) in modules {
            let out = gpu.run(entry, words, &[&zeros]);
            assert_ne!(out[0], gpu::SENTINEL, "the kernel stored nothing");
        }
        println!("{RAN}");
        return;
    }
    common::require_serialization_lock();
    let child = Command::new(std::env::current_exe().expect("this test binary"))
        .args([test, "--exact", "--nocapture"])
        .env(CHILD, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_PRINTF_ENABLE", "1")
        .env("VK_LAYER_PRINTF_TO_STDOUT", "1")
        .output()
        .expect("the test runs itself");
    let stdout = String::from_utf8_lossy(&child.stdout).replace("\r\n", "\n");
    let stderr = String::from_utf8_lossy(&child.stderr);
    println!("{stdout}");
    eprintln!("{stderr}");
    assert!(child.status.success(), "the child run failed");
    if !stdout.contains(RAN) {
        return; // the child declared its skip
    }
    let layer = vulkane::safe::Instance::enumerate_layer_properties()
        .expect("layers enumerate")
        .iter()
        .any(|l| l.name() == "VK_LAYER_KHRONOS_validation");
    if !layer {
        println!("NOT CHECKED: the printed text, because the validation layer is not installed");
        return;
    }
    for (_, _, expected) in modules {
        assert!(
            stdout.contains(expected.as_str()),
            "the device did not print {expected:?}"
        );
    }
}
