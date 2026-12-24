// SPDX-License-Identifier: MIT OR Apache-2.0
//! The row 9h `Sample` kernels: one block of [`THREADS`] threads, thread `t` samples a rank-1 table at the coordinate
//! `coords[t]` into `out[t]`. One kernel per filter and address mode. The reference is unpopped's CPU oracle.
//!
//! All three buffers hold exactly [`THREADS`] cells, so the bound range of the table is its extent.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, SampleAddress, SampleFilter, Stmt,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{F32, U32};

/// Threads launched and the cells of each buffer.
pub const THREADS: u32 = 256;

fn at(buffer: u32, index: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![E::Local(index)],
    }
}

fn kernel(filter: SampleFilter, address: SampleAddress) -> KernelFn {
    let body = vec![
        Stmt::Let {
            local: 0,
            init: E::Exec(ExecId::ThreadIdx(0)),
        },
        Stmt::Load {
            local: 1,
            place: at(1, 0),
        },
        Stmt::Sample {
            local: 2,
            buffer: 0,
            coords: vec![E::Local(1)],
            filter,
            address,
            layer: None,
        },
        Stmt::Store {
            place: at(2, 0),
            value: E::Local(2),
        },
    ];
    let mut k = KernelFn::new(
        "sampled",
        F32,
        vec![
            Param::buffer("table", F32, BufferRole::Read, Some(1)),
            Param::buffer("coords", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(F32),
            LocalDecl::scalar(F32),
        ],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]));
    k
}

/// One kernel per filter and address mode, with a label.
pub fn kernels() -> Vec<(&'static str, KernelFn)> {
    use SampleAddress::{Clamp, Wrap};
    use SampleFilter::{Linear, Nearest};
    vec![
        ("nearest clamp", kernel(Nearest, Clamp)),
        ("nearest wrap", kernel(Nearest, Wrap)),
        ("linear clamp", kernel(Linear, Clamp)),
        ("linear wrap", kernel(Linear, Wrap)),
    ]
}

/// The table: every cell distinct.
pub fn table() -> Vec<f32> {
    (0..THREADS)
        .map(|i| (i * 7 % THREADS) as f32 + 0.125)
        .collect()
}

/// Coordinates from well below the table to well above it, with the edges, halves and exact integers among them.
pub fn coords() -> Vec<f32> {
    let n = THREADS as f32;
    let mut c = vec![
        0.0,
        -0.0,
        0.5,
        1.0,
        1.5,
        -0.25,
        -0.5,
        -1.0,
        -1.5,
        n - 1.0,
        n - 0.5,
        n - 0.25,
        n,
        n + 0.5,
        -n,
        -n - 0.5,
        3.0 * n + 2.75,
        -3.0 * n - 2.75,
        100_000.3,
        -100_000.3,
    ];
    let mut x = -300.0_f32;
    while c.len() < THREADS as usize {
        c.push(x);
        x += 3.7;
    }
    c
}

/// What `out` must hold, as bits, by the oracle.
pub fn expected(k: &KernelFn) -> Vec<u32> {
    let len = i64::from(THREADS);
    let f = |data: &[f32]| KernelArg::Buffer(TypedBuffer::from_f32(&[len], data));
    let mut args = [f(&table()), f(&coords()), f(&vec![0.0; THREADS as usize])];
    run_launch(k, &mut args).expect("the oracle runs the kernel");
    let KernelArg::Buffer(out) = &args[2] else {
        panic!("the result stays a buffer");
    };
    out.to_f64_vec()
        .into_iter()
        .map(|v| (v as f32).to_bits())
        .collect()
}

/// The `table` and `coords` buffers as the device takes them.
pub fn inputs() -> [Vec<u32>; 2] {
    [table(), coords()].map(|v| v.into_iter().map(f32::to_bits).collect())
}
