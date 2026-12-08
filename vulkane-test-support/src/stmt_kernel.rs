// SPDX-License-Identifier: MIT OR Apache-2.0
//! A one-statement kernel for the "this statement is not lowered, and here is why" tests (ROADMAP row 9f): a `U32`
//! kernel of one `ReadWrite` buffer whose body is `stmt` alone, launched as one block of one thread.

use unpopped::exec::ExecId;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, ScheduleHint, Stmt,
};
use unpopped_vocab::ElementKind::U32;

/// The kernel whose whole body is `stmt`.
pub fn kernel_with(stmt: Stmt) -> KernelFn {
    let mut k = KernelFn::new(
        "one_stmt",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![stmt]),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k
}

/// The `NVIDIA-specific` statements that carry no operands, with the phrase their refusal must contain.
pub fn nvidia_unit_statements() -> Vec<(&'static str, Stmt, &'static str)> {
    vec![
        ("GridDepWait", Stmt::GridDepWait, "dependent launch"),
        (
            "GridDepLaunchDependents",
            Stmt::GridDepLaunchDependents,
            "dependent launch",
        ),
        ("WgmmaCommit", Stmt::WgmmaCommit, "wgmma"),
        ("WgmmaFence", Stmt::WgmmaFence, "wgmma"),
    ]
}

/// One-store kernels through the byte-addressed places `Place::Raw` and `Place::AllocRaw` (unpopped 0.57, ROADMAP U9c): no emitter here
/// lowers them, and each must refuse by naming the place rather than spell a wrong address. The kernels pass the kernel checker (a declared
/// allocation admits `AllocRaw`), so the refusal under test is the emitter's own. (Recovered 2026-11-27 from the `take-unpopped-0.57.0`
/// branch: main had no test of this refusal.)
#[must_use]
pub fn raw_place_kernels() -> Vec<(&'static str, KernelFn)> {
    let at = |place| {
        let mut k = kernel_with(Stmt::Store {
            place,
            value: ScalarExpr::ConstInt(1, U32),
        });
        k.allocs = vec![AllocDecl::new(
            "tile",
            MemorySpace::Shared,
            U32,
            Extent::Static(4),
        )];
        k
    };
    vec![
        (
            "Raw",
            at(Place::Raw {
                buffer: 0,
                byte_offset: ScalarExpr::ConstInt(0, U32),
                elem: U32,
            }),
        ),
        (
            "AllocRaw",
            at(Place::AllocRaw {
                alloc: 0,
                byte_offset: ScalarExpr::ConstInt(0, U32),
                elem: U32,
            }),
        ),
    ]
}

/// `Stmt::Assume` (unpopped 0.64, U50) is a pure value fact that every emitter OMITS: undefined behaviour on a device when false, so emitting
/// nothing cannot change defined behaviour. The pairs are `(label, without, with)`: the same kernel with and without the statement(s), each
/// `with` kernel checker-valid. The test of an emitter is byte-equal emission of the two, plus a control that two different kernels do NOT
/// emit equal text (so the equality is not vacuous).
#[must_use]
pub fn assume_pairs() -> Vec<(&'static str, KernelFn, KernelFn)> {
    let store = |v: i64| Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: ScalarExpr::ConstInt(i128::from(v), U32),
    };
    // a thread index below the launch's 32 (the unpopped fixture's fact): true on every thread
    let fact = || Stmt::Assume {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpLt,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(ScalarExpr::ConstInt(32, U32)),
        ),
    };
    let kernel = |body: Vec<Stmt>| {
        let mut k = KernelFn::new(
            "assume_probe",
            U32,
            vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
            vec![],
            Block(body),
        );
        k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        k
    };
    vec![
        (
            "first",
            kernel(vec![store(7)]),
            kernel(vec![fact(), store(7)]),
        ),
        (
            "between and last",
            kernel(vec![store(1), store(2)]),
            kernel(vec![store(1), fact(), store(2), fact()]),
        ),
        ("alone", kernel(vec![]), kernel(vec![fact()])),
    ]
}

/// The 22 libm members unpopped 0.66.0 added to `UnaryOp` (15) and `BinaryOp` (7), each as a checker-valid-or-named kernel over one `F32`
/// load and store: `(name, kernel)`. Many are refused by the CHECKER (`OpNotComputed`: the oracle does not compute them yet), the rest reach
/// the emitter, which must refuse BY NAME with a typed error and never panic. `Ldexp`, `Jn` and `Yn` carry an integer-valued operand
/// (`3.0`), the only form the checker admits for them.
#[must_use]
pub fn libm_kernels() -> Vec<(&'static str, KernelFn)> {
    use unpopped_vocab::ElementKind::F32;
    let place = || Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
    };
    let x = || Box::new(ScalarExpr::Local(0));
    let int_valued = || Box::new(ScalarExpr::Const(3.0));
    let kernel = |value: ScalarExpr| {
        let mut k = KernelFn::new(
            "libm_probe",
            F32,
            vec![Param::buffer("out", F32, BufferRole::ReadWrite, Some(1))],
            vec![LocalDecl::scalar(F32)],
            Block(vec![
                Stmt::Load {
                    local: 0,
                    place: place(),
                },
                Stmt::Store {
                    place: place(),
                    value,
                },
            ]),
        );
        k.launch = Some(LaunchShape::new([32, 1, 1], [1, 1, 1]));
        k
    };
    let mut out = Vec::new();
    for (name, op) in [
        ("Erfinv", UnaryOp::Erfinv),
        ("Erfcinv", UnaryOp::Erfcinv),
        ("Erfcx", UnaryOp::Erfcx),
        ("Normcdf", UnaryOp::Normcdf),
        ("Normcdfinv", UnaryOp::Normcdfinv),
        ("Tgamma", UnaryOp::Tgamma),
        ("Sinpi", UnaryOp::Sinpi),
        ("Cospi", UnaryOp::Cospi),
        ("J0", UnaryOp::J0),
        ("J1", UnaryOp::J1),
        ("Y0", UnaryOp::Y0),
        ("Y1", UnaryOp::Y1),
        ("CylBesselI0", UnaryOp::CylBesselI0),
        ("CylBesselI1", UnaryOp::CylBesselI1),
        ("RoundAway", UnaryOp::RoundAway),
    ] {
        out.push((name, kernel(ScalarExpr::Unary(op, x()))));
    }
    for (name, op, first_is_int) in [
        ("Hypot", BinaryOp::Hypot, false),
        ("Rhypot", BinaryOp::Rhypot, false),
        ("Ldexp", BinaryOp::Ldexp, false),
        ("RemIeee", BinaryOp::RemIeee, false),
        ("Fdim", BinaryOp::Fdim, false),
        ("Jn", BinaryOp::Jn, true),
        ("Yn", BinaryOp::Yn, true),
    ] {
        let (a, b) = match (name, first_is_int) {
            ("Ldexp", _) => (x(), int_valued()),
            (_, true) => (int_valued(), x()),
            _ => (x(), x()),
        };
        out.push((name, kernel(ScalarExpr::Binary(op, a, b))));
    }
    out
}

/// `Stmt::ScheduleHint` (unpopped 0.66.0, U55) means nothing: the oracle runs a kernel as if the hint were absent, ignoring it is always
/// correct, and it is never a fence or a barrier. Every emitter here OMITS it. `(label, without, with)`: the same kernel with and without
/// the hint (both kinds, `Barrier` and `GroupBarrier`) in three placements; the emitter test is byte-equal emission plus a control that two
/// different kernels do NOT emit equal text.
#[must_use]
pub fn schedule_hint_pairs() -> Vec<(&'static str, KernelFn, KernelFn)> {
    let store = |v: i64| Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, U32)],
        },
        value: ScalarExpr::ConstInt(i128::from(v), U32),
    };
    let barrier = || Stmt::ScheduleHint {
        hint: ScheduleHint::Barrier { mask: 0 },
    };
    let group = || Stmt::ScheduleHint {
        hint: ScheduleHint::GroupBarrier {
            mask: 0x8,
            size: 2,
            id: 1,
        },
    };
    let kernel = |body: Vec<Stmt>| {
        let mut k = KernelFn::new(
            "hint_probe",
            U32,
            vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
            vec![],
            Block(body),
        );
        k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        k
    };
    vec![
        (
            "first",
            kernel(vec![store(7)]),
            kernel(vec![barrier(), store(7)]),
        ),
        (
            "between and last, both kinds",
            kernel(vec![store(1), store(2)]),
            kernel(vec![store(1), group(), store(2), barrier()]),
        ),
        ("alone", kernel(vec![]), kernel(vec![group()])),
    ]
}

/// Every multimem form the unpopped checker admits (0.66.0, 0.66.5 and 0.66.7), as `(label, kernel)` over a launch of two devices: the
/// reducing read (`Stmt::MulticastLoadReduce`, PTX `multimem.ld_reduce`), the reduction into every copy (`Stmt::AtomicRmw` on a
/// `Place::Multicast`, `multimem.red`) and the store to every copy (`Stmt::Store` on a `Place::Multicast`, `multimem.st`). No emitter
/// here lowers any of them: each must refuse with a typed error, never lower and never panic. The test asserts each kernel is
/// checker-valid, so a refusal is the emitter's own and not the checker's.
#[must_use]
pub fn multimem_kernels() -> Vec<(String, KernelFn)> {
    use unpopped::exec::Scope;
    use unpopped_vocab::ElementKind::{F32, F64, I32, I64, U32, U64};
    let place = || Place::Multicast {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    let kernel = |t: unpopped_vocab::ElementKind, stmt: Stmt| {
        let mut k = KernelFn::new(
            "multimem_probe",
            t,
            vec![Param::buffer("buf", t, BufferRole::ReadWrite, Some(1))],
            vec![LocalDecl::scalar(t)],
            Block(vec![stmt]),
        );
        k.launch = Some(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_devices(2));
        k
    };
    let value = |t: unpopped_vocab::ElementKind| {
        if matches!(t, F32 | F64) {
            ScalarExpr::Const(1.0)
        } else {
            ScalarExpr::ConstInt(1, t)
        }
    };
    let mut out = Vec::new();
    // ld_reduce: (element, ops)
    let ld: [(unpopped_vocab::ElementKind, &[AtomicOp]); 6] = [
        (
            I32,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            U32,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            I64,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            U64,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (F32, &[AtomicOp::Add]),
        (F64, &[AtomicOp::Add]),
    ];
    for (t, ops) in ld {
        for op in ops {
            for order in [MemoryOrder::Relaxed, MemoryOrder::Acquire] {
                out.push((
                    format!("ld_reduce {t:?} {op:?} {order:?}"),
                    kernel(
                        t,
                        Stmt::MulticastLoadReduce {
                            local: 0,
                            place: place(),
                            op: *op,
                            order,
                        },
                    ),
                ));
            }
        }
    }
    // red: an AtomicRmw on a Multicast place (no `old`, order Relaxed or Release, scope Block, Device or System)
    let red: [(unpopped_vocab::ElementKind, &[AtomicOp]); 5] = [
        (
            I32,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            U32,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            I64,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (
            U64,
            &[
                AtomicOp::Add,
                AtomicOp::Min,
                AtomicOp::Max,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
            ],
        ),
        (F32, &[AtomicOp::Add]),
    ];
    let red_f64: [(unpopped_vocab::ElementKind, &[AtomicOp]); 1] = [(F64, &[AtomicOp::Add])];
    for (t, ops) in red.into_iter().chain(red_f64) {
        for op in ops {
            for order in [MemoryOrder::Relaxed, MemoryOrder::Release] {
                for scope in [Scope::Block, Scope::Device, Scope::System] {
                    out.push((
                        format!("red {t:?} {op:?} {order:?} {scope:?}"),
                        kernel(
                            t,
                            Stmt::AtomicRmw {
                                op: *op,
                                place: place(),
                                value: value(t),
                                old: None,
                                order,
                                scope,
                            },
                        ),
                    ));
                }
            }
        }
    }
    // st: a Store to a Multicast place (I32, U32, F32)
    for t in [I32, U32, F32] {
        out.push((
            format!("st {t:?}"),
            kernel(
                t,
                Stmt::Store {
                    place: place(),
                    value: value(t),
                },
            ),
        ));
    }
    out
}
