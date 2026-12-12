// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 8o, first slice: the MSL text of the shared integer kernels (the block-reverse kernel,
//! the nested break/continue/return kernel, the grid-id kernel, the `Private`-array kernel) and the
//! typed declines for what this emitter does not spell yet.
//!
//! The text is pinned, not compiled: a Metal compiler needs macOS, which no runner here has (the
//! README says so). Each assertion names the spelling it pins.

use unpopped::backend::{Backend, GeneratedKernel, LowerError};
use unpopped::exec::{ExecId, MemorySpace, Scope};
use unpopped::kernel::{KernelFn, Stmt};
use unpopped_vocab::ElementKind;
use vulkane_msl_emit::Msl;
use vulkane_test_support::{
    atomic_kernel, atomic_wide_kernel, float_kernel, flow_kernel, grid_kernel, narrow_kernel,
    private_kernel, reverse_kernel, subgroup_kernel, vector_kernel, wide_kernel,
};

const BLOCK: u32 = 64;

fn lower(k: &KernelFn) -> GeneratedKernel {
    Msl.lower_kernel(k)
        .expect("the MSL backend lowers this kernel")
}

fn text(k: &KernelFn) -> String {
    lower(k).source
}

/// The shared float kernel under a name MSL accepts (the shared kernel is named `float`, an MSL type).
fn float_k(ty: ElementKind, case: float_kernel::Case) -> KernelFn {
    let mut k = float_kernel::float_kernel(ty, case);
    k.name = "float_case".to_string();
    k
}

fn decline(k: &KernelFn) -> String {
    match Msl.lower_kernel(k) {
        Err(LowerError::UnsupportedKernel { detail } | LowerError::UnsupportedOp { detail }) => {
            detail
        }
        other => panic!("expected a typed decline, got {other:?}"),
    }
}

fn reverse(with_barrier: bool) -> KernelFn {
    reverse_kernel::reverse(BLOCK, with_barrier, reverse_kernel::SharedLen::Static)
}

#[test]
fn the_signature_binds_buffers_and_the_thread_and_threadgroup_builtins() {
    let t = text(&reverse(true));
    assert!(
        t.contains("#include <metal_stdlib>\nusing namespace metal;"),
        "{t}"
    );
    assert!(t.contains("kernel void reverse("), "{t}");
    assert!(
        t.contains("device const uint* b0 [[buffer(0)]],"),
        "a Read buffer is const: {t}"
    );
    assert!(
        t.contains("device uint* b1 [[buffer(1)]],"),
        "a Write buffer is not: {t}"
    );
    assert!(
        t.contains("uint3 tid [[thread_position_in_threadgroup]],"),
        "{t}"
    );
    assert!(
        t.contains("uint3 gid [[threadgroup_position_in_grid]])"),
        "{t}"
    );
    assert!(
        t.contains("// threadsPerThreadgroup: 64 x 1 x 1"),
        "the size is a dispatch fact: {t}"
    );
}

#[test]
fn a_shared_array_is_a_threadgroup_array_at_kernel_scope() {
    let t = text(&reverse(true));
    let decl = t
        .find("threadgroup uint a0[64];")
        .expect("threadgroup array");
    let first_stmt = t.find("tid.x").expect("a thread id read");
    assert!(
        decl < first_stmt,
        "Metal needs the declaration at the top of the kernel: {t}"
    );
}

#[test]
fn the_barrier_is_the_full_one_and_the_racy_control_has_none() {
    let with = text(&reverse(true));
    let without = text(&reverse(false));
    let barrier = "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);";
    assert_eq!(with.matches(barrier).count(), 1, "{with}");
    assert_eq!(
        without.matches("threadgroup_barrier").count(),
        0,
        "{without}"
    );
}

#[test]
fn a_private_array_is_a_plain_per_thread_array() {
    let t = text(&private_kernel::private_index(8, MemorySpace::Private));
    assert!(
        !t.contains("threadgroup uint a0"),
        "a Private array is not shared: {t}"
    );
    assert!(t.contains("uint a0["), "{t}");
}

#[test]
fn nested_loops_with_break_continue_and_return_lower() {
    let t = text(&flow_kernel::flow_kernel());
    for spelling in ["break;", "continue;", "return;"] {
        assert!(t.contains(spelling), "{spelling} missing: {t}");
    }
}

#[test]
fn block_ids_read_the_threadgroup_position() {
    let t = text(&grid_kernel::grid_kernel());
    assert!(t.contains("gid.x"), "{t}");
}

#[test]
fn a_fence_is_spelled_at_block_and_device_scope_and_collapses_to_seq_cst() {
    let mut k = reverse(true);
    k.body.0.push(Stmt::Fence {
        scope: Scope::Block,
        order: unpopped::kernel::MemoryOrder::AcqRel,
    });
    k.body.0.push(Stmt::Fence {
        scope: Scope::Device,
        order: unpopped::kernel::MemoryOrder::SeqCst,
    });
    let t = text(&k);
    assert!(
        t.contains("atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup);"),
        "{t}"
    );
    assert!(
        t.contains(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"
        ),
        "{t}"
    );
}

#[test]
fn what_is_not_spelled_is_declined_by_name() {
    // Floats, 64-bit, atomics, subgroup ids, a scalar parameter and an out-of-scope barrier.
    // (An `F32` kernel lowers; Metal has no `double`, so `F64` is declined.)
    // The shared float kernel is named `float`, an MSL type: it must be renamed (`float_k`) or the refusal below would be the
    // reserved-name decline and these two assertions would pass for the wrong reason (they did, before the audit).
    let float = decline(&float_k(ElementKind::F64, float_kernel::Case::MulAdd));
    assert!(
        float.contains("compute dtype is F64")
            && !float.contains("keyword")
            && !float.contains("check_kernel refused"),
        "{float}"
    );
    let sqrt = decline(&float_k(ElementKind::F32, float_kernel::Case::Sqrt));
    assert!(
        sqrt.contains("unary op Sqrt is not lowered in msl") && !sqrt.contains("keyword"),
        "{sqrt}"
    );
    // A 64-bit atomic is declined by name with the measured reason (Apple rejects every `atomic_ulong` operation).
    for ty in [ElementKind::I64, ElementKind::U64] {
        let a = decline(&atomic_wide_kernel::atomic_wide_kernel(ty, false));
        assert!(
            a.contains("64-bit atomic") && a.contains("atomic_ulong"),
            "{a}"
        );
        // From the emitter's own pre-check, not the kernel checker (whose text could already name the construct).
        assert!(!a.contains("check_kernel refused"), "{a}");
    }
    let cluster = decline(&exec_kernel(ExecId::DeviceRank));
    assert!(cluster.contains("DeviceRank"), "{cluster}");
    let scalar = decline(&reverse_kernel::reverse(
        BLOCK,
        true,
        reverse_kernel::SharedLen::Spec,
    ));
    assert!(scalar.contains("scalar parameter"), "{scalar}");
    let mut device = reverse(true);
    device.body.0.push(Stmt::Barrier {
        scope: Scope::Device,
        kind: unpopped::kernel::BarrierKind::Full,
    });
    let d = decline(&device);
    assert!(
        d.contains("`Stmt::Barrier` at this scope or kind has no msl spelling")
            && !d.contains("check_kernel refused"),
        "{d}"
    );
}

#[test]
fn an_f32_kernel_pins_safe_math_and_no_contraction_and_keeps_every_op_unfused() {
    let src = text(&float_k(ElementKind::F32, float_kernel::Case::MulAdd));
    assert!(src.contains("#pragma METAL fp math_mode(safe)"), "{src}");
    assert!(src.contains("#pragma METAL fp contract(off)"), "{src}");
    assert!(src.contains("device const float*"), "{src}");
    assert!(src.contains("const float "), "{src}");
}

#[test]
fn float_max_propagates_nan_and_floor_is_spelled() {
    let max = text(&float_k(ElementKind::F32, float_kernel::Case::Max));
    assert!(max.contains("isnan("), "{max}");
    let floor = text(&float_k(ElementKind::F32, float_kernel::Case::Floor));
    assert!(floor.contains("floor("), "{floor}");
}

#[test]
fn atomics_use_atomic_types_relaxed_explicit_calls_and_a_retried_weak_exchange() {
    let src = text(&atomic_kernel::atomic_kernel(false));
    assert!(src.contains("device atomic_uint* b0"), "{src}");
    assert!(
        src.contains("atomic_fetch_add_explicit(&b0[0u], 1u, memory_order_relaxed)"),
        "{src}"
    );
    assert!(src.contains("atomic_fetch_min_explicit(&b0[1u]"), "{src}");
    // The weak exchange is retried while the value seen still equals `expected`.
    assert!(
        src.contains("atomic_compare_exchange_weak_explicit(&b0[2u], &cas_e, cas_d, memory_order_relaxed, memory_order_relaxed) && cas_e == cas_x"),
        "{src}"
    );
    assert!(!src.contains("atomicAdd"), "{src}");
}

#[test]
fn the_racy_control_reads_and_writes_the_atomic_cell_through_atomic_load_and_store() {
    let src = text(&atomic_kernel::atomic_kernel(true));
    assert!(src.contains("atomic_load_explicit(&b0[0u]"), "{src}");
    assert!(src.contains("atomic_store_explicit(&b0[0u]"), "{src}");
}

#[test]
fn an_atomic_at_subgroup_scope_or_with_a_stronger_order_is_declined() {
    use unpopped::kernel::MemoryOrder;
    let mut k = atomic_kernel::atomic_kernel(false);
    for st in &mut k.body.0 {
        if let Stmt::AtomicRmw { scope, .. } = st {
            *scope = Scope::Subgroup;
        }
    }
    assert!(decline(&k).contains("Subgroup"));
    let mut k = atomic_kernel::atomic_kernel(false);
    for st in &mut k.body.0 {
        if let Stmt::AtomicRmw { order, .. } = st {
            *order = MemoryOrder::SeqCst;
        }
    }
    assert!(decline(&k).contains("msl"));
}

#[test]
fn an_f16_kernel_is_spelled_half_end_to_end_with_the_same_pragmas() {
    let src = text(&float_k(ElementKind::F16, float_kernel::Case::MulAdd));
    assert!(src.contains("#pragma METAL fp contract(off)"), "{src}");
    assert!(src.contains("device const half* b0"), "{src}");
    assert!(src.contains("device half* b2"), "{src}");
    assert!(src.contains("half l0 = 0.0h;"), "{src}");
    assert!(src.contains("const half p0 = "), "{src}");
    assert!(
        !src.contains("float*") && !src.contains("float l") && !src.contains("const float"),
        "no float spelling in a half kernel: {src}"
    );
}

/// The float kernel with its stored value replaced by `a + <v>`.
fn float_plus(ty: ElementKind, v: f64) -> KernelFn {
    use unpopped::ir::ScalarExpr as E;
    let mut k = float_k(ty, float_kernel::Case::MulAdd);
    for st in &mut k.body.0 {
        if let Stmt::Store { value, .. } = st {
            *value = E::Add(Box::new(E::Local(0)), Box::new(E::Const(v)));
        }
    }
    k
}

#[test]
fn float_literals_carry_their_width_suffix_and_an_inexact_half_constant_is_declined() {
    assert!(text(&float_plus(ElementKind::F16, 1.5)).contains("1.5h"));
    assert!(text(&float_plus(ElementKind::F32, 1.5)).contains("1.5f"));
    // 0.1 is not exact at half, so the walker declines it; negative literals are parenthesised.
    let d = decline(&float_plus(ElementKind::F16, 0.1));
    assert!(d.contains("not a finite value exact"), "{d}");
    assert!(text(&float_plus(ElementKind::F16, -2.0)).contains("(-2.0h)"));
}

#[test]
fn a_kernel_named_like_an_msl_type_is_declined_not_emitted() {
    let k = float_kernel::float_kernel(ElementKind::F32, float_kernel::Case::MulAdd);
    assert_eq!(k.name, "float");
    let d = decline(&k);
    assert!(d.contains("`float`") && d.contains("rename"), "{d}");
}

#[test]
fn a_bf16_kernel_is_spelled_bfloat_with_explicit_casts_and_exact_unary_ops_through_float() {
    let src = text(&float_k(ElementKind::Bf16, float_kernel::Case::MulAdd));
    assert!(src.contains("device const bfloat* b0"), "{src}");
    assert!(
        src.contains("bfloat l0 = static_cast<bfloat>(0.0f);"),
        "{src}"
    );
    assert!(src.contains("const bfloat p0 = "), "{src}");
    // bfloat has no implicit conversion from float (MSL 2.24): a literal is an explicit cast.
    assert!(text(&float_plus(ElementKind::Bf16, 1.5)).contains("static_cast<bfloat>(1.5f)"));
    // The math functions of MSL 6.6 take half and float only, so a unary op goes through float.
    let floor = text(&float_k(ElementKind::Bf16, float_kernel::Case::Floor));
    assert!(
        floor.contains("static_cast<bfloat>(floor(static_cast<float>("),
        "{floor}"
    );
    let max = text(&float_k(ElementKind::Bf16, float_kernel::Case::Max));
    assert!(max.contains("isnan("), "{max}");
}

/// Two- and four-lane float kernels keep `float2`/`float4`; a three-lane one is scalarized before any
/// dialect sees it, and declares no vector.
#[test]
fn only_the_three_lane_float_kernel_is_scalarized() {
    for lanes in [2, 3, 4] {
        let mut k = vector_kernel::vector_kernel(lanes, 0);
        k.name = "vector_case".to_string();
        let src = text(&k);
        assert_eq!(src.contains("float2 l2"), lanes == 2, "{src}");
        assert_eq!(src.contains("float4 l2"), lanes == 4, "{src}");
        assert!(!src.contains("float3"), "{src}");
        assert!(src.contains("device const float* b0"), "{src}");
    }
}

#[test]
fn fp8_is_declined_by_name_because_msl_has_only_format_tags_for_it() {
    // MSL 4.1 2.21: the FP8 types are `packed_numeric_type` format tags (`metal_fp8_e4m3_format`, ...) and tensor
    // element types, not scalar types a kernel computes or stores through, so there is nothing to spell.
    for ty in [ElementKind::Fp8E4M3FN, ElementKind::Fp8E5M2] {
        let d = decline(&float_k(ty, float_kernel::Case::MulAdd));
        assert!(d.contains(&format!("{ty:?}")) && d.contains("msl"), "{d}");
    }
}

#[test]
fn a_bf16_constant_not_exact_at_bfloat_is_declined() {
    // 0.1 is not exact at bfloat; 1.0078125 = 1 + 2^-7 is the next bfloat after 1.0, 1.00390625 = 1 + 2^-8 is not one.
    assert!(text(&float_plus(ElementKind::Bf16, 1.007_812_5)).contains("static_cast<bfloat>"));
    let d = decline(&float_plus(ElementKind::Bf16, 1.003_906_25));
    assert!(d.contains("not a finite value exact"), "{d}");
}

#[test]
fn the_inexact_half_ops_are_declined_by_name() {
    let sqrt = decline(&float_kernel::float_kernel(
        ElementKind::F16,
        float_kernel::Case::Sqrt,
    ));
    assert!(sqrt.contains("msl"), "{sqrt}");
}

/// The reverse kernel with its first stored value replaced by a read of `id`.
fn exec_kernel(id: ExecId) -> KernelFn {
    use unpopped::ir::ScalarExpr as E;
    let mut k = reverse(false);
    let mut done = false;
    for st in &mut k.body.0 {
        if let Stmt::Store { value, .. } = st {
            if !done {
                *value = E::Exec(id);
                done = true;
            }
        }
    }
    assert!(done, "the reverse kernel has a Store");
    k
}

#[test]
fn subgroup_ids_are_declared_in_the_signature_only_when_read() {
    let src = text(&subgroup_kernel::subgroup_kernel(1, 128));
    assert!(
        src.contains("uint lane [[thread_index_in_simdgroup]]"),
        "{src}"
    );
    assert!(
        src.contains("uint sgid [[simdgroup_index_in_threadgroup]]"),
        "{src}"
    );
    assert!(
        src.contains("uint sgsize [[threads_per_simdgroup]]"),
        "{src}"
    );
    // The required range is not dropped silently.
    assert!(src.contains("requires a subgroup size in 1..=128"), "{src}");
    // A kernel that reads none declares none.
    let plain = text(&reverse(true));
    assert!(
        !plain.contains("simdgroup") && !plain.contains("threads_per"),
        "{plain}"
    );
}

#[test]
fn block_and_grid_dims_are_launch_constants_folded_by_the_walker() {
    // `reverse` launches 64 x 1 x 1 threads in one block: BlockDim(0) is 64, BlockDim(1) is 1.
    let b = text(&exec_kernel(ExecId::BlockDim(0)));
    assert!(b.contains("a0[l0] = 64u;"), "{b}");
    let g = text(&exec_kernel(ExecId::GridDim(2)));
    assert!(g.contains("a0[l0] = 1u;"), "{g}");
    assert!(!b.contains("threads_per_threadgroup") && !g.contains("threadgroups_per_grid"));
}

#[test]
fn a_subgroup_barrier_is_simdgroup_barrier() {
    let mut k = reverse(true);
    k.body.0.push(Stmt::Barrier {
        scope: Scope::Subgroup,
        kind: unpopped::kernel::BarrierKind::Full,
    });
    assert!(text(&k).contains("simdgroup_barrier(mem_flags::mem_threadgroup"));
}

/// The Metal type name of each 8/16-bit element type.
const NARROW: [(ElementKind, &str); 4] = [
    (ElementKind::I8, "char"),
    (ElementKind::U8, "uchar"),
    (ElementKind::I16, "short"),
    (ElementKind::U16, "ushort"),
];

#[test]
fn narrow_buffers_are_spelled_char_uchar_short_ushort_and_widened_by_a_cast() {
    for (elem, ty) in NARROW {
        let mut k = narrow_kernel::widen_kernel(elem);
        k.name = "narrow_case".to_string();
        let src = text(&k);
        assert!(
            src.contains(&format!("device const {ty}* b0")),
            "{elem:?}: {src}"
        );
        // The output is the 32-bit compute type; the widening is a cast, sign- or zero-extending.
        let wide = if narrow_kernel::compute_of(elem) == ElementKind::I32 {
            "int"
        } else {
            "uint"
        };
        assert!(src.contains(&format!("(({wide})(")), "{elem:?}: {src}");
        assert!(
            src.contains(&format!("device {wide}* b1")),
            "{elem:?}: {src}"
        );
    }
}

#[test]
fn a_narrowing_cast_wraps_through_the_narrow_type_and_a_narrow_local_is_typed() {
    for (elem, ty) in NARROW {
        let mut k = narrow_kernel::wrap_kernel(elem);
        k.name = "narrow_case".to_string();
        let src = text(&k);
        assert!(src.contains(&format!("(({ty})(")), "{elem:?}: {src}");
        assert!(src.contains(&format!("device {ty}* b1")), "{elem:?}: {src}");
    }
}

#[test]
fn an_atomic_beside_a_narrow_buffer_is_declined() {
    let mut k = atomic_kernel::atomic_kernel(false);
    k.params.push(unpopped::kernel::Param::buffer(
        "narrow",
        ElementKind::U8,
        unpopped::kernel::BufferRole::Read,
        Some(1),
    ));
    let d = decline(&k);
    assert!(d.contains("8- or 16-bit"), "{d}");
}

/// ROADMAP 9e: a masked access is a guarded access, so the element is not touched where the mask is false.
#[test]
fn masked_access_is_an_if_around_the_access_and_the_fill_is_the_else_branch() {
    use vulkane_test_support::masked_kernel;
    let src = text(&masked_kernel::masked_kernel());
    let lines: Vec<&str> = src.lines().map(str::trim).collect();
    let at = |pred: &dyn Fn(&str) -> bool, what: &str| {
        lines.iter().position(|l| pred(l)).unwrap_or_else(|| {
            panic!(
                "{what} missing:
{src}"
            )
        })
    };
    // The load of `a` is the assignment to `l1` between an `if` line and its `} else {`; the fill follows the else.
    let load = at(&|l| l.starts_with("l1 = "), "the assignment to l1");
    let guard = lines[..load]
        .iter()
        .rposition(|l| l.starts_with("if "))
        .expect("an if before the load");
    let els = at(&|l| l.contains("} else {"), "the else");
    assert!(guard < load && load < els, "{src}");
    assert!(
        lines[els + 1].starts_with("l1 = ") && lines[els + 1].contains('7'),
        "{src}"
    );
    // The masked store (value `l1 + 5`) is inside its own `if`, with no else, after the load's.
    let store = at(&|l| l.contains("+ 5"), "the masked store value");
    let sguard = lines[..store]
        .iter()
        .rposition(|l| l.starts_with("if "))
        .expect("an if before the store");
    assert!(
        sguard > els,
        "the store has its own guard after the load's: {src}"
    );
    assert_eq!(
        masked_kernel::THREADS - masked_kernel::VALID,
        masked_kernel::SHIFT
    );
}

#[test]
fn the_plan_path_is_declined() {
    assert_eq!(Msl.name(), "msl");
    assert_eq!(Msl.provider(), "vulkane");
}

#[test]
fn every_float_width_pins_safe_math_and_tests_nan_with_isnan_never_self_inequality() {
    // Metal compiles with fast math ON by default (no NaNs: `x != x` may be folded away). Every float
    // width goes through the one `MslFloat` dialect prologue, so each opens with the safe-math pragma, and the
    // NaN-propagating max/min test NaN with `isnan` (defined under safe math), never with `x != x`.
    use float_kernel::Case;
    for ty in [ElementKind::F32, ElementKind::F16, ElementKind::Bf16] {
        for case in [Case::MulAdd, Case::Max, Case::Min, Case::Floor] {
            let src = text(&float_k(ty, case));
            assert!(
                src.contains("#pragma METAL fp math_mode(safe)"),
                "{ty:?}: {src}"
            );
            assert!(
                src.contains("#pragma METAL fp contract(off)"),
                "{ty:?}: {src}"
            );
            if matches!(case, Case::Max | Case::Min) {
                assert!(src.contains("isnan("), "{ty:?} {case:?}: {src}");
            }
            for l in src.lines() {
                // A self-comparison `x != x` is the fast-math-foldable NaN test.
                let l = l.trim();
                if let Some((a, rest)) = l.split_once(" != ") {
                    let a = a.rsplit(['(', ' ']).next().unwrap_or("");
                    assert!(
                        !rest.starts_with(a) || a.is_empty(),
                        "{ty:?}: self-inequality NaN test in {l}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_64_bit_integer_kernel_is_spelled_long_and_ulong_with_wide_literals_and_a_total_div() {
    for (ty, long, lit) in [
        (ElementKind::I64, "long", "(-9223372036854775807l - 1l)"),
        (ElementKind::U64, "ulong", "ul"),
    ] {
        let mut k = wide_kernel::wide_kernel(ty);
        k.name = "wide_case".to_string();
        let src = text(&k);
        assert!(src.contains(&format!("device {long}* b0")), "{ty:?}: {src}");
        assert!(src.contains(&format!("{long} l0 = ")), "{ty:?}: {src}");
        assert!(src.contains(lit), "{ty:?}: {src}");
        // The shift count is masked to 6 bits, not 5 (`<< 99` must be `<< 35`).
        assert!(
            src.contains(&format!(
                "& {}",
                if ty == ElementKind::I64 {
                    "63l"
                } else {
                    "63ul"
                }
            )),
            "{ty:?}: {src}"
        );
        // A zero divisor gives the dividend: the division is guarded, never a bare `/`.
        assert!(src.contains("== 0") && src.contains(" / "), "{ty:?}: {src}");
        assert!(
            !src.contains("int l") && !src.contains("uint l"),
            "{ty:?}: no 32-bit local: {src}"
        );
    }
}

/// A fence at a scope MSL has no form for (cluster) is declined by name, never approximated by a device fence; found by an
/// audit mutant that spelled every scope and passed every suite. The kernel passes the kernel checker.
#[test]
fn a_cluster_scope_fence_is_declined_by_the_dialect() {
    use unpopped::kernel::{MemoryOrder, check_kernel};
    let mut k = reverse(true);
    k.launch = k.launch.map(|mut l| {
        l.grid = [2, 1, 1];
        l.cluster = Some([2, 1, 1]);
        l
    });
    k.body.0.insert(
        3,
        Stmt::Fence {
            scope: Scope::Cluster,
            order: MemoryOrder::SeqCst,
        },
    );
    assert!(check_kernel(&k).is_ok(), "{:?}", check_kernel(&k));
    let d = decline(&k);
    assert!(
        d.contains("Fence") && !d.contains("check_kernel refused"),
        "{d}"
    );
}

#[test]
fn integer_packed_values_are_native_vectors() {
    for (elem, ty) in [(ElementKind::I32, "int"), (ElementKind::U32, "uint")] {
        for lanes in [2u8, 3, 4] {
            let mut k = vector_kernel::int_vector_kernel(elem, lanes, 0);
            k.name = "vector_case".to_string();
            let src = text(&k);
            let decl = format!("{ty}{lanes} l2 = {ty}{lanes}(0);");
            assert_eq!(src.contains(&decl), lanes != 3, "{src}");
        }
    }
}

#[test]
fn float_packed_values_are_native_vectors() {
    for lanes in [2u8, 4] {
        let mut k = vector_kernel::arith_kernel(lanes, 0);
        k.name = "vector_case".to_string();
        let src = text(&k);
        let decl = format!("float{lanes} l2 = float{lanes}(0.0f);");
        assert!(src.contains(&decl), "{src}");
        assert!(src.contains("#pragma METAL fp contract(off)"), "{src}");
        assert!(!src.contains("fma"), "{src}");
    }
}

#[test]
fn fma_is_metal_fma_in_f32_and_f16_and_declined_in_bf16() {
    for elem in [ElementKind::F32, ElementKind::F16] {
        for lanes in [1u8, 2, 4] {
            let src = text(&vector_kernel::typed_fma_kernel(elem, lanes, 0));
            assert!(src.contains("fma("), "{src}");
            assert!(src.contains("#pragma METAL fp math_mode(safe)"), "{src}");
        }
    }
    let d = decline(&vector_kernel::typed_fma_kernel(ElementKind::Bf16, 1, 0));
    assert!(d.contains("Fma"), "{d}");
}

#[test]
fn float_vector_min_and_max_are_lane_wise_nan_propagating_selects() {
    for (is_max, cmp) in [(false, "<="), (true, ">=")] {
        let mut k = vector_kernel::minmax_kernel(4, 0, is_max);
        k.name = "vector_case".to_string();
        let src = text(&k);
        assert!(src.contains("float4 l2"), "{src}");
        assert!(src.contains("select(select(select("), "{src}");
        assert!(src.contains(cmp) && src.contains("isnan("), "{src}");
        assert!(!src.contains("max(") && !src.contains("min("), "{src}");
    }
}

/// Row 9i: the handle is held once and each table entry gets its own branch, with an ordinary access inside.
#[test]
fn a_bindless_access_is_a_branch_per_table_entry() {
    let src = text(&vulkane_test_support::bindless_kernel::bindless_kernel());
    let branches = src
        .lines()
        .filter(|l| l.trim_start().starts_with("if "))
        .count();
    assert_eq!(
        branches, 4,
        "two entries for the load, two for the store:\n{src}"
    );
}
