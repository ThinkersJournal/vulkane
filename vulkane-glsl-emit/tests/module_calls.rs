// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP 8g, device calls in GLSL: `vulkane_glsl_emit::lower_module` on a two-deep call chain with an early
//! `Return` in a callee, compiled by `glslangValidator`, validated by `spirv-val` and run on a device.

use unpopped::backend::LowerError;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped_vocab::ElementKind::U32;
use vulkane_test_support::{common, glslang, gpu};

fn c(v: i128) -> E {
    E::ConstInt(v, U32)
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn call(callee: u32, args: Vec<E>, result: u32) -> Stmt {
    Stmt::Call {
        callee,
        args: args.into_iter().map(CallArg::Scalar).collect(),
        result: Some(result),
    }
}

/// `double(x) = x + x`.
fn double() -> KernelFn {
    let mut f = KernelFn::new(
        "double",
        U32,
        vec![Param::scalar("x", U32, 0)],
        vec![LocalDecl::scalar(U32); 2],
        Block(vec![Stmt::Let {
            local: 1,
            init: add(E::Local(0), E::Local(0)),
        }]),
    );
    f.result = Some(1);
    f
}

/// `pick(a, b)`: `a` when `a < b` (returned early), else `double(a) + b`.
fn pick() -> KernelFn {
    let mut f = KernelFn::new(
        "pick",
        U32,
        vec![Param::scalar("a", U32, 0), Param::scalar("b", U32, 1)],
        vec![LocalDecl::scalar(U32); 4],
        Block(vec![
            Stmt::Let {
                local: 2,
                init: E::Local(0),
            },
            Stmt::If {
                cond: E::Binary(
                    BinaryOp::CmpLt,
                    Box::new(E::Local(0)),
                    Box::new(E::Local(1)),
                ),
                then: Block(vec![Stmt::Return]),
                els: Block(vec![]),
            },
            call(2, vec![E::Local(0)], 3),
            Stmt::Assign {
                local: 2,
                value: add(E::Local(3), E::Local(1)),
            },
        ]),
    );
    f.result = Some(2);
    f
}

/// Thread `t` stores `pick(t, 100)`. The entry is function 0, so callees come after their callers by index.
fn module() -> Module {
    let mut entry = KernelFn::new(
        "calls",
        U32,
        vec![
            Param::buffer("input", U32, BufferRole::Read, None),
            Param::buffer("output", U32, BufferRole::Write, None),
        ],
        vec![LocalDecl::scalar(U32); 2],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: E::Exec(ExecId::ThreadIdx(0)),
            },
            call(1, vec![E::Local(0), c(100)], 1),
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![E::Local(0)],
                },
                value: E::Local(1),
            },
        ]),
    );
    entry.launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, pick(), double()])
}

#[test]
fn callees_are_written_before_their_callers() {
    let k = vulkane_glsl_emit::lower_module(&module(), 0).expect("lowers");
    let at = |s: &str| {
        k.source
            .find(s)
            .unwrap_or_else(|| panic!("{s}\n{}", k.source))
    };
    assert!(at("uint fn2(uint a0)") < at("uint fn1(uint a0, uint a1)"));
    assert!(at("uint fn1(uint a0, uint a1)") < at("void main()"));
}

/// `bump(src, dst, i)`: `dst[i] = src[i] + 1`.
fn bump() -> KernelFn {
    KernelFn::new(
        "bump",
        U32,
        vec![
            Param::buffer("src", U32, BufferRole::Read, None),
            Param::buffer("dst", U32, BufferRole::Write, None),
            Param::scalar("i", U32, 0),
        ],
        vec![LocalDecl::scalar(U32); 2],
        Block(vec![
            Stmt::Load {
                local: 1,
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![E::Local(0)],
                },
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![E::Local(0)],
                },
                value: add(E::Local(1), c(1)),
            },
        ]),
    )
}

/// `twice(x, y, i)`: `bump(x, y, i)`, so `bump`'s buffers are bound through two calls, in swapped order.
fn twice() -> KernelFn {
    KernelFn::new(
        "twice",
        U32,
        vec![
            Param::buffer("y", U32, BufferRole::Write, None),
            Param::buffer("x", U32, BufferRole::Read, None),
            Param::scalar("i", U32, 0),
        ],
        vec![LocalDecl::scalar(U32); 1],
        Block(vec![on(2, 1, 0, E::Local(0))]),
    )
}

/// A call of function `callee` on the caller's buffers `src` and `dst`.
fn on(callee: u32, src: u32, dst: u32, i: E) -> Stmt {
    Stmt::Call {
        callee,
        args: vec![
            CallArg::Buffer(src),
            CallArg::Buffer(dst),
            CallArg::Scalar(i),
        ],
        result: None,
    }
}

/// Thread `t`: `b[t] = a[t] + 1` through `twice`, then `d[t] = b[t] + 1` by a second binding of `bump`.
fn buffer_module() -> Module {
    let mut entry = KernelFn::new(
        "buffer_calls",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, None),
            Param::buffer("b", U32, BufferRole::ReadWrite, None),
            Param::buffer("d", U32, BufferRole::Write, None),
        ],
        vec![LocalDecl::scalar(U32); 1],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: E::Exec(ExecId::ThreadIdx(0)),
            },
            Stmt::Call {
                callee: 1,
                args: vec![
                    CallArg::Buffer(1),
                    CallArg::Buffer(0),
                    CallArg::Scalar(E::Local(0)),
                ],
                result: None,
            },
            on(2, 1, 2, E::Local(0)),
        ]),
    );
    entry.launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, twice(), bump()])
}

#[test]
fn a_callee_is_written_once_for_each_set_of_buffers() {
    let k = vulkane_glsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    for f in [
        "void fn2_0_1(uint a0)",
        "void fn2_1_2(uint a0)",
        "void fn1_1_0(uint a0)",
    ] {
        assert_eq!(k.source.matches(f).count(), 1, "{f}\n{}", k.source);
    }
}

#[test]
fn buffer_arguments_match_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_glsl_emit::lower_module(&buffer_module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_buffer_calls") else {
        return;
    };
    let a: Vec<u32> = (0..256).map(|i| i * 7).collect();
    // `gpu.run` returns the last buffer: `d`.
    let got = gpu.run("main", &words, &[&a, &[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        assert_eq!(g, a[t] + 2, "thread {t}\n{}", k.source);
    }
}

#[test]
fn an_allocation_in_a_callee_is_declined_by_name() {
    let mut m = module();
    m.fns[2].allocs.push(AllocDecl::new(
        "scratch",
        MemorySpace::Private,
        U32,
        Extent::Static(4),
    ));
    match vulkane_glsl_emit::lower_module(&m, 0) {
        Err(LowerError::UnsupportedKernel { detail }) => {
            assert!(detail.contains("an allocation in a callee"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_two_deep_call_with_an_early_return_matches_the_host_on_a_device() {
    common::require_serialization_lock();
    let k = vulkane_glsl_emit::lower_module(&module(), 0).expect("lowers");
    let Some(words) = glslang::glslang_words(&k) else {
        return;
    };
    if let Some((ok, err)) = glslang::validates(&words) {
        assert!(ok, "{err}\n{}", k.source);
    }
    let Some(gpu) = gpu::Gpu::open("glsl_module_calls") else {
        return;
    };
    let got = gpu.run("main", &words, &[&[0u32; 256]]);
    for (t, &g) in got.iter().enumerate() {
        let t = t as u32;
        let want = if t < 100 { t } else { t + t + 100 };
        assert_eq!(g, want, "thread {t}\n{}", k.source);
    }
}
