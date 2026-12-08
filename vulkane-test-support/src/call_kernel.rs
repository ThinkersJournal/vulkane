// SPDX-License-Identifier: MIT OR Apache-2.0
//! Modules with device calls (ROADMAP 8g), shared by the emitters' `module_calls` tests.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt,
};
use unpopped_vocab::ElementKind::U32;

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
pub fn module() -> Module {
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
pub fn buffer_module() -> Module {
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

/// `pair(a, b) -> (p, q)`: `(a, b)` when `a < b` (returned early), else `(a + b, a + a)`.
fn pair() -> KernelFn {
    let set = |local, value| Stmt::Assign { local, value };
    KernelFn::new(
        "pair",
        U32,
        vec![Param::scalar("a", U32, 0), Param::scalar("b", U32, 1)],
        vec![LocalDecl::scalar(U32); 4],
        Block(vec![
            Stmt::Let {
                local: 2,
                init: E::Local(0),
            },
            Stmt::Let {
                local: 3,
                init: E::Local(1),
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
            set(2, add(E::Local(0), E::Local(1))),
            set(3, add(E::Local(0), E::Local(0))),
        ]),
    )
    .with_result(2)
    .with_results([3])
}

/// Thread `t` takes both values of `pair(t, 100)`, then the first alone by a `Call`, then calls it for nothing, and
/// stores `p + 1000 q + 1000000 first` (see [`tuple_want`]).
pub fn tuple_module() -> Module {
    let args = || vec![CallArg::Scalar(E::Local(0)), CallArg::Scalar(c(100))];
    let times = |a, k| E::Mul(Box::new(a), Box::new(c(k)));
    let mut entry = KernelFn::new(
        "tuple_calls",
        U32,
        vec![
            Param::buffer("input", U32, BufferRole::Read, None),
            Param::buffer("output", U32, BufferRole::Write, None),
        ],
        vec![LocalDecl::scalar(U32); 4],
        Block(vec![
            Stmt::Let {
                local: 0,
                init: E::Exec(ExecId::ThreadIdx(0)),
            },
            Stmt::CallTuple {
                callee: 1,
                args: args(),
                results: vec![1, 2],
            },
            Stmt::Call {
                callee: 1,
                args: args(),
                result: Some(3),
            },
            Stmt::Call {
                callee: 1,
                args: args(),
                result: None,
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![E::Local(0)],
                },
                value: add(
                    add(E::Local(1), times(E::Local(2), 1000)),
                    times(E::Local(3), 1_000_000),
                ),
            },
        ]),
    );
    entry.launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, pair()])
}

/// What thread `t` of [`tuple_module`] stores.
pub fn tuple_want(t: u32) -> u32 {
    let (p, q) = if t < 100 { (t, 100) } else { (t + 100, t + t) };
    p + 1000 * q + 1_000_000 * p
}
