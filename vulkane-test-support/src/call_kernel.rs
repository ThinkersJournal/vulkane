// SPDX-License-Identifier: MIT OR Apache-2.0
//! Modules with device calls (ROADMAP 8g), shared by the emitters' `module_calls` tests.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{
    AtomicOp, Block, BodyText, BufferRole, CallArg, Effects, ExternDecl, GroupKind, KernelFn,
    LocalDecl, LocalGroup, MemoryOrder, Module, Param, ParamKind, Place, Stmt, StructField,
    TargetBody,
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

/// `mix(k, {a, b}) = a + 1000 b + k`, the middle two values arriving as one struct parameter.
fn mix() -> KernelFn {
    KernelFn::new(
        "mix",
        U32,
        vec![
            Param::scalar("k", U32, 0),
            Param::structure(
                "pair",
                vec![StructField::new("a", U32, 1), StructField::new("b", U32, 2)],
            ),
        ],
        vec![LocalDecl::scalar(U32); 4],
        Block(vec![Stmt::Let {
            local: 3,
            init: add(
                add(
                    E::Local(1),
                    E::Mul(Box::new(E::Local(2)), Box::new(c(1000))),
                ),
                E::Local(0),
            ),
        }]),
    )
    .with_result(3)
}

/// Thread `t` calls `mix` with a struct written out, `{t, 100}`, and with a local group whose members are
/// `(100, t)`, in that order, and stores `first + 1000003 second` (see [`struct_want`]).
pub fn struct_module() -> Module {
    let mut entry = KernelFn::new(
        "struct_calls",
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
            Stmt::Let {
                local: 1,
                init: c(100),
            },
            Stmt::Call {
                callee: 1,
                args: vec![
                    CallArg::Scalar(c(7)),
                    CallArg::Struct(vec![E::Local(0), c(100)]),
                ],
                result: Some(2),
            },
            Stmt::Call {
                callee: 1,
                args: vec![CallArg::Scalar(c(3)), CallArg::Group(0)],
                result: Some(3),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![E::Local(0)],
                },
                value: add(
                    E::Local(2),
                    E::Mul(Box::new(E::Local(3)), Box::new(c(1_000_003))),
                ),
            },
        ]),
    )
    .with_group(LocalGroup::new(
        "swapped",
        GroupKind::Struct {
            field_names: vec!["a".into(), "b".into()],
        },
        vec![1, 0],
    ));
    entry.launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, mix()])
}

/// What thread `t` of [`struct_module`] stores.
pub fn struct_want(t: u32) -> u32 {
    let first = t + 100_000 + 7;
    let second = 100 + 1000 * t + 3;
    first.wrapping_add(second.wrapping_mul(1_000_003))
}

/// [`buffer_module`]'s callees with rank-1 parameters, which an array argument needs, under an entry with arrays of
/// 256 in `spaces` and `body` after `l0 = ` the thread index.
fn over_arrays(name: &str, spaces: &[MemorySpace], body: Vec<Stmt>) -> Module {
    let ranked = |mut f: KernelFn| {
        for p in &mut f.params {
            if let ParamKind::Buffer { rank, .. } = &mut p.kind {
                *rank = Some(1);
            }
        }
        f
    };
    let mut all = vec![Stmt::Let {
        local: 0,
        init: E::Exec(ExecId::ThreadIdx(0)),
    }];
    all.extend(body);
    let mut entry = KernelFn::new(
        name,
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, None),
            Param::buffer("b", U32, BufferRole::Write, None),
        ],
        vec![LocalDecl::scalar(U32); 2],
        Block(all),
    );
    entry.allocs = spaces
        .iter()
        .map(|&s| AllocDecl::new("t", s, U32, Extent::Static(256)))
        .collect();
    entry.launch = Some(LaunchShape::new([256, 1, 1], [1, 1, 1]));
    Module::new(vec![entry, ranked(twice()), ranked(bump())])
}

/// `b[t] = a[t] + 3` by way of a shared array (filled through two calls) and a private one.
pub fn array_module() -> Module {
    let call = |callee, args: [CallArg; 2]| {
        let mut args = args.to_vec();
        args.push(CallArg::Scalar(E::Local(0)));
        Stmt::Call {
            callee,
            args,
            result: None,
        }
    };
    over_arrays(
        "array_calls",
        &[MemorySpace::Shared, MemorySpace::Private],
        vec![
            call(1, [CallArg::Alloc(0), CallArg::Buffer(0)]),
            call(2, [CallArg::Alloc(0), CallArg::Alloc(1)]),
            call(2, [CallArg::Alloc(1), CallArg::Buffer(1)]),
        ],
    )
}

/// `b[t] = a[t] + 11`: a callee adds 10 atomically to a shared array, which the entry then reads.
pub fn array_atomic_module() -> Module {
    let mut m = over_arrays(
        "array_atomic_calls",
        &[MemorySpace::Shared],
        vec![
            Stmt::Call {
                callee: 2,
                args: vec![
                    CallArg::Buffer(0),
                    CallArg::Alloc(0),
                    CallArg::Scalar(E::Local(0)),
                ],
                result: None,
            },
            Stmt::Load {
                local: 1,
                place: Place::Alloc {
                    alloc: 0,
                    index: E::Local(0),
                },
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 1,
                    coords: vec![E::Local(0)],
                },
                value: E::Local(1),
            },
        ],
    );
    // The checker holds `twice`, which passes its `y` on, to the same role.
    for (f, p) in [(1, 0), (2, 1)] {
        m.fns[f].params[p] = Param::buffer("y", U32, BufferRole::ReadWrite, Some(1));
    }
    m.fns[2].body.0.push(Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: Place::Logical {
            buffer: 1,
            coords: vec![E::Local(0)],
        },
        value: c(10),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Block,
    });
    m
}

/// `b[t] = a[t] + 11`, `d[t] = b[t] + 11`: [`buffer_module`] with `bump` adding 10 to `dst[i]` atomically after storing
/// it, so `b` and `d` are atomic through the callee alone.
pub fn buffer_atomic_module() -> Module {
    let mut m = buffer_module();
    // The checker wants an atomic's buffer `ReadWrite` all the way up the calls.
    for (f, p) in [(0, 2), (1, 0), (2, 1)] {
        m.fns[f].params[p] = Param::buffer("rw", U32, BufferRole::ReadWrite, None);
    }
    m.fns[2].body.0.push(Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: Place::Logical {
            buffer: 1,
            coords: vec![E::Local(0)],
        },
        value: c(10),
        old: None,
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    });
    m
}

/// [`module`] with an `ExternCall` of a linked symbol in `double`, two calls below the entry.
pub fn extern_module() -> Module {
    let decl = ExternDecl::new("fast_inc", vec![U32], vec![U32], Effects::pure()).with_body(
        TargetBody::new(
            "cuda-ptx",
            BodyText::Symbol {
                library: "libdevice".into(),
                symbol: "__nv_inc".into(),
            },
        ),
    );
    let mut m = module();
    let f = &mut m.fns[2];
    f.locals.push(LocalDecl::scalar(U32));
    f.body.0.push(Stmt::ExternCall {
        decl: 0,
        args: vec![E::Local(0)],
        results: vec![2],
        places: Vec::new(),
    });
    m.with_externs(vec![decl])
}
