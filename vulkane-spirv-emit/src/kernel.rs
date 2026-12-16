// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Backend::lower_kernel`: the kernel layer (`unpopped::kernel::KernelFn`) lowered to a SPIR-V
//! compute module. ROADMAP rows 8a (workgroup memory) and 8b (barriers and fences), first slice.
//!
//! ## What v1 lowers
//!
//! - **Integer kernels only**: `compute` is `I32` or `U32`, and every buffer, shared array and
//!   local has that element type. A float kernel is a typed decline (the thread ids are integers,
//!   and a float kernel needs casts this slice does not spell).
//! - **Parameters**: `Buffer`, one storage buffer per parameter at set 0, binding = the
//!   parameter's index (a `Read` buffer is decorated `NonWritable`), and the extent scalar above.
//!   Any other `I32`/`U32` scalar parameter makes the kernel **viewed** (see the `views` module):
//!   ranked buffers read through strides and a base offset from a params block, at dense bindings.
//!   `Struct` parameters, peer/multicast places and (outside a viewed kernel) multi-coordinate
//!   places are declined.
//! - **Launch**: the kernel must name a [`LaunchShape`](unpopped::exec::LaunchShape); its `block`
//!   is the `LocalSize`, `BlockDim`/`GridDim` are constants from it. `grid_dims` that depend on a
//!   parameter are declined.
//! - **Workgroup memory** (row 8a): `MemorySpace::Shared` arrays become `OpVariable Workgroup` of
//!   array type. A dynamic extent (`Extent::Param`) names a scalar parameter of the compute dtype,
//!   which is lowered as an `OpSpecConstant` (default 1) whose `SpecId` is **the parameter's index**;
//!   the array length is that constant and the parameter's local takes its value at entry. **The
//!   extent is therefore fixed per pipeline, not per dispatch**: the host sets it when it creates the
//!   pipeline.
//! - **Byte-addressed places** (row 8h): see the `raw` module.
//! - **Statements**: `Let`, `Load`, `Assign`, `Store`, `Barrier`, `Fence` and the structured control
//!   flow of row 8g (`If`, `For`, `While`, `Break`, `Continue`, `Return`; see the `flow` module). Atomics,
//!   collectives and everything else is declined naming the statement.
//!
//! ## Barriers and fences (row 8b)
//!
//! `Barrier { Block, Full }` is `OpControlBarrier Workgroup Workgroup AcquireRelease|WorkgroupMemory|UniformMemory`.
//! **Deviation from the ROADMAP text, deliberate:** the semantics also name `UniformMemory`
//! (storage buffers), because Unpopped's `Barrier` is "the only ordering a kernel has" and a
//! CUDA `__syncthreads()` orders global writes within the block too; naming only
//! `WorkgroupMemory` would leave a buffer write unordered. `Barrier { Subgroup, Full }` is the same
//! with the `Subgroup` scope. `Fence` is `OpMemoryBarrier`: `Acquire`/`Release`/`AcqRel` map to
//! their SPIR-V semantics, and **`SeqCst` collapses to `AcquireRelease`** (Vulkan's SPIR-V
//! environment has no sequentially consistent barrier). The `Device` fence scope is `Device`.
//!
//! A barrier under thread-divergent control is refused by `check_kernel` (`BarrierDivergent`), which
//! runs first, so it is a typed decline carrying the checker's answer and is never silently moved.

mod atomic;
mod check;
mod declare;
mod flow;
mod module;
mod print;
mod raw;
mod sample;
mod views;

use std::cell::RefCell;

use rspirv::binary::{Assemble, Disassemble};
use rspirv::spirv::{
    ExecutionMode, ExecutionModel, FunctionControl, MemorySemantics, Scope as SpvScope,
    StorageClass, Word,
};
use unpopped::backend::{Decline, DeclinedOp, GeneratedKernel, LowerError, Spelling};
use unpopped::exec::{ExecId, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{BarrierKind, Block, KernelFn, MemoryOrder, ParamKind, Place, Stmt};
use unpopped::types::Ty;
use unpopped_vocab::ElementKind;

use crate::cast::Rte;
use crate::family::Family;
use crate::ops::{Em, PlanIo, Temps, lo};
use crate::{KernelSeams, lower_body};
use atomic::Atomics;
use check::check_scope;
use declare::{Module, declare};
use flow::Flow;
pub(crate) use module::lower_module;

/// A typed refusal of the kernel layer: `UnsupportedKernel` carrying `what`.
fn refuse(kernel: &KernelFn, what: impl std::fmt::Display) -> LowerError {
    LowerError::UnsupportedKernel {
        detail: format!("spirv backend: {what} (kernel `{}`)", kernel.name),
    }
}

/// The variant name of a statement: the `Debug` text up to the first non-identifier character.
fn stmt_name(s: &Stmt) -> String {
    let text = format!("{s:?}");
    text.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

/// Decorate every float add, subtract and multiply `NoContraction`, so a driver cannot fuse a
/// multiply and an add into an FMA the source does not ask for (fuel#568). The Unpopped oracle rounds a
/// statement once at f64, so it cannot tell fused from unfused: the evidence is the instruction count
/// and a host `f32` reference.
fn no_contraction(m: &mut rspirv::dr::Module) {
    use rspirv::dr::{Instruction, Operand};
    use rspirv::spirv::{Decoration, Op};
    let ids: Vec<Word> = m
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .filter(|i| matches!(i.class.opcode, Op::FAdd | Op::FSub | Op::FMul))
        .filter_map(|i| i.result_id)
        .collect();
    for id in ids {
        m.annotations.push(Instruction::new(
            Op::Decorate,
            None,
            None,
            vec![
                Operand::IdRef(id),
                Operand::Decoration(Decoration::NoContraction),
            ],
        ));
    }
}

/// Declare `Int64` for a module that has a 64-bit integer type but does not declare it yet: a 32-bit kernel reaches
/// one through a local or a `Cast`.
fn declare_int64(m: &mut rspirv::dr::Module) {
    use rspirv::dr::{Instruction, Operand};
    use rspirv::spirv::{Capability, Op};
    let wide = m.types_global_values.iter().any(|i| {
        i.class.opcode == Op::TypeInt && i.operands.first() == Some(&Operand::LiteralBit32(64))
    });
    let declared = m
        .capabilities
        .iter()
        .any(|i| i.operands.first() == Some(&Operand::Capability(Capability::Int64)));
    if wide && !declared {
        m.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(Capability::Int64)],
        ));
    }
}

/// Declare `FMAKHR` and `SPV_KHR_fma` for a module that has an `OpFmaKHR`.
fn declare_fma(m: &mut rspirv::dr::Module) {
    use rspirv::dr::{Instruction, Operand};
    use rspirv::spirv::{Capability, Op};
    let used = m
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.instructions)
        .any(|i| i.class.opcode == Op::FmaKHR);
    if used {
        m.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(Capability::FMAKHR)],
        ));
        m.extensions.push(Instruction::new(
            Op::Extension,
            None,
            None,
            vec![Operand::LiteralString("SPV_KHR_fma".to_string())],
        ));
    }
}

/// A `u32` id value as the compute dtype: a bitcast at 32 bits. At 64 bits it stays the `u32` the IR
/// types an execution id as; the kernel reaches its dtype through a `Cast`.
fn widen(e: &mut Em, u32_t: Word, x: Word) -> Result<Word, LowerError> {
    let t = e.t;
    if t == u32_t || e.fam.keeps_u32_ids() {
        Ok(x)
    } else {
        lo(e.b.bitcast(t, None, x))
    }
}

/// The execution ids: the builtin variables and the launch shape.
struct Builtins {
    u32_t: Word,
    vec3: Word,
    local_id: Word,
    group_id: Word,
    /// `[SubgroupLocalInvocationId, SubgroupId, SubgroupSize]` when the launch names a subgroup range.
    subgroup: Option<[Word; 3]>,
    block: [u32; 3],
    grid: [u32; 3],
}

impl Builtins {
    /// The `axis` component of a builtin vector as the compute dtype.
    fn builtin_axis(&self, em: &RefCell<Em>, var: Word, axis: u8) -> Result<Spelling, LowerError> {
        let mut e = em.borrow_mut();
        let v = lo(e.b.load(self.vec3, None, var, None, []))?;
        let x =
            lo(e.b.composite_extract(self.u32_t, None, v, [u32::from(axis)]))?;
        let x = widen(&mut e, self.u32_t, x)?;
        Ok(Spelling::Spelled(x.to_string()))
    }

    /// The subgroup builtin `which` (lane, subgroup index, size) as the compute dtype.
    fn subgroup_builtin(&self, em: &RefCell<Em>, which: usize) -> Result<Spelling, LowerError> {
        let Some(var) = self.subgroup.map(|v| v[which]) else {
            return Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Kernel,
                why: "a subgroup id needs a launch that names a subgroup size range".to_string(),
            }));
        };
        let mut e = em.borrow_mut();
        let x = lo(e.b.load(self.u32_t, None, var, None, []))?;
        let x = widen(&mut e, self.u32_t, x)?;
        Ok(Spelling::Spelled(x.to_string()))
    }

    /// The spelling of an execution id.
    fn exec(&self, em: &RefCell<Em>, id: ExecId) -> Result<Spelling, LowerError> {
        let axis = |a: u8| (a < 3).then_some(usize::from(a));
        match id {
            ExecId::ThreadIdx(a) if axis(a).is_some() => self.builtin_axis(em, self.local_id, a),
            ExecId::BlockIdx(a) if axis(a).is_some() => self.builtin_axis(em, self.group_id, a),
            ExecId::BlockDim(a) | ExecId::GridDim(a) if axis(a).is_some() => {
                let v = if matches!(id, ExecId::BlockDim(_)) {
                    self.block
                } else {
                    self.grid
                };
                let dim = v[usize::from(a)];
                if em.borrow().fam.keeps_u32_ids() {
                    // An execution id is a `u32`; a wide or float kernel keeps it so.
                    return Ok(Spelling::Spelled(
                        em.borrow_mut()
                            .b
                            .constant_bit32(self.u32_t, dim)
                            .to_string(),
                    ));
                }
                let dtype = em.borrow().dtype;
                Ok(em.borrow_mut().constant_int(i64::from(dim), dtype))
            }
            ExecId::LaneId => self.subgroup_builtin(em, 0),
            ExecId::SubgroupId => self.subgroup_builtin(em, 1),
            ExecId::SubgroupSize => self.subgroup_builtin(em, 2),
            other => Ok(Spelling::Declined(Decline::UnsupportedOp {
                op: DeclinedOp::Kernel,
                why: format!("execution id {other:?} is not lowered by the spirv backend v1"),
            })),
        }
    }
}

/// Everything the statement walk needs: the expression emitter and the module-level ids.
struct Kc<'k> {
    kernel: &'k KernelFn,
    em: RefCell<Em>,
    builtins: Builtins,
    /// The params block of a viewed kernel.
    params: Option<views::Params>,
    /// One storage-buffer variable per parameter.
    bufs: Vec<Word>,
    /// The SPIR-V element type of each parameter's buffer.
    buf_elem: Vec<Word>,
    /// The SPIR-V type of each local (the compute dtype, or an 8/16-bit one).
    local_ty: Vec<Word>,
    /// One workgroup variable per allocation.
    allocs: Vec<Word>,
    /// One function-scope variable per local.
    locals: Vec<Word>,
    /// `(merge, continue)` labels of the enclosing loops, innermost last.
    loops: RefCell<Vec<(Word, Word)>>,
    /// The atomic capabilities declared so far.
    declared: atomic::Declared,
    /// The device functions a `Call` can reach (ROADMAP 8g); `None` in a kernel lowered alone.
    calls: Option<module::Calls>,
}

impl Kc<'_> {
    fn t(&self) -> Word {
        self.em.borrow().t
    }

    /// A `u32` constant.
    fn u32_const(&self, v: u32) -> Word {
        self.em
            .borrow_mut()
            .b
            .constant_bit32(self.builtins.u32_t, v)
    }

    /// The value of local `i`.
    fn local(&self, i: u32) -> Result<Spelling, LowerError> {
        let mut e = self.em.borrow_mut();
        let slot = usize::try_from(i).expect("local id fits usize");
        let (t, var) = (self.local_ty[slot], self.locals[slot]);
        Ok(Spelling::Spelled(
            lo(e.b.load(t, None, var, None, []))?.to_string(),
        ))
    }

    /// Lower an expression to its result id.
    fn expr(&self, e: &unpopped::ir::ScalarExpr) -> Result<Word, LowerError> {
        let tys: Vec<Ty> = vulkane_kernel_text::local_tys(self.kernel);
        let (local, exec) = (|i| self.local(i), |id| self.builtins.exec(&self.em, id));
        let dtype = self.em.borrow().dtype;
        let seams = KernelSeams {
            local: &local,
            exec: &exec,
            tys: &tys,
            dtype,
        };
        lower_body(&self.em, e, Some(&seams))
    }

    fn store_local(&self, local: u32, value: Word) -> Result<(), LowerError> {
        let var = self.locals[usize::try_from(local).expect("local id fits usize")];
        lo(self.em.borrow_mut().b.store(var, value, None, []))
    }

    fn stmt(&self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { .. } | Stmt::Assign { .. } | Stmt::Load { .. } | Stmt::Store { .. } => {
                self.data(s)
            }
            Stmt::MaskedLoad { .. } | Stmt::MaskedStore { .. } => self.masked(s),
            // One thread's lane reorder: one assignment per result from the source lane the constant list names.
            Stmt::LaneShuffle {
                values,
                lanes,
                results,
            } => {
                for (r, &lane) in results.iter().zip(lanes) {
                    let Some(v) = values.get(usize::from(lane)) else {
                        return Err(refuse(
                            self.kernel,
                            "a lane shuffle names a lane past its values",
                        ));
                    };
                    self.assign(*r, v)?;
                }
                Ok(())
            }
            Stmt::Barrier { .. } | Stmt::Fence { .. } => Barriers { kc: self }.sync(s),
            Stmt::AtomicRmw { .. } | Stmt::AtomicCas { .. } | Stmt::AtomicCasWeak { .. } => {
                Atomics { kc: self }.atomic(s)
            }
            Stmt::Sample { .. } => self.sample(s),
            Stmt::Print { parts } => self.print(parts),
            Stmt::If { .. }
            | Stmt::For { .. }
            | Stmt::While { .. }
            | Stmt::Break
            | Stmt::Continue
            | Stmt::Return => Flow { kc: self }.flow(s),
            Stmt::Call {
                callee,
                args,
                result,
            } if self.calls.is_some() => self.call(*callee, args, result.as_slice()),
            Stmt::CallTuple {
                callee,
                args,
                results,
            } if self.calls.is_some() => self.call(*callee, args, results),
            // U50 (unpopped 0.64): omitted, as in the shared walker. `OpAssumeTrueKHR` needs `SPV_KHR_expect_assume`, which
            // this emitter does not enable; a hint is a later row, after the extension's documented use is read.
            Stmt::Assume { .. } => Ok(()),
            // U55 (unpopped 0.66): a scheduling hint (`sched_barrier`-style) means nothing and ignoring it is always correct (the
            // migration note); it is never a fence or a barrier. Omitted; no AMD lowering is spelled.
            Stmt::ScheduleHint { .. } => Ok(()),
            other => Err(refuse(
                self.kernel,
                format!(
                    "`Stmt::{}` is not lowered (v1: Let, Load, Assign, Store, MaskedLoad, MaskedStore, block/subgroup Barrier, Fence, 32-bit AtomicRmw/AtomicCas, control flow){}",
                    stmt_name(other),
                    vulkane_kernel_text::not_lowered_note(other)
                        .map_or_else(String::new, |n| format!(": {n}"))
                ),
            )),
        }
    }

    /// `Let`, `Assign`, `Load` and `Store`.
    fn data(&self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Let { local, init: value } | Stmt::Assign { local, value } => {
                self.assign(*local, value)
            }
            Stmt::Load { local, place } => Memory { kc: self }.load_stmt(*local, place),
            Stmt::Store { place, value } => Memory { kc: self }.store_stmt(place, value),
            _ => unreachable!("`stmt` routes only data statements here"),
        }
    }

    /// Predicated access (ROADMAP 9e) as the structured `If` it means: the access sits in the taken arm only, so the
    /// memory is not touched where the mask is false (no bounds check, no race record). A `OpSelect` of a load would
    /// still execute it.
    fn masked(&self, s: &Stmt) -> Result<(), LowerError> {
        let (mask, then, els) = match s {
            Stmt::MaskedLoad {
                local,
                place,
                mask,
                fill,
            } => (
                mask,
                Block(vec![Stmt::Load {
                    local: *local,
                    place: place.clone(),
                }]),
                Block(vec![Stmt::Assign {
                    local: *local,
                    value: fill.clone(),
                }]),
            ),
            Stmt::MaskedStore { place, value, mask } => (
                mask,
                Block(vec![Stmt::Store {
                    place: place.clone(),
                    value: value.clone(),
                }]),
                Block(vec![]),
            ),
            _ => unreachable!("`stmt` routes only masked statements here"),
        };
        Flow { kc: self }.lower_if(mask, &then, &els)
    }

    fn assign(&self, local: u32, value: &ScalarExpr) -> Result<(), LowerError> {
        let v = self.expr(value)?;
        self.store_local(local, v)
    }
}

/// Places: pointers into buffers and arrays, and the loads and stores through them.
struct Memory<'a, 'k> {
    kc: &'a Kc<'k>,
}

impl Memory<'_, '_> {
    /// The SPIR-V type of the element `place` names.
    fn place_ty(&self, place: &Place) -> Word {
        match place {
            Place::Logical { buffer, .. } => {
                self.kc.buf_elem[usize::try_from(*buffer).expect("buffer id fits usize")]
            }
            _ => self.kc.t(),
        }
    }

    /// Whether `place` is an element of a `Bf16` buffer, held as its 16 bits.
    fn bf16_element(&self, place: &Place) -> bool {
        let Place::Logical { buffer, .. } = place else {
            return false;
        };
        let slot = usize::try_from(*buffer).expect("buffer id fits usize");
        matches!(
            self.kc.kernel.params[slot].kind,
            ParamKind::Buffer {
                elem: ElementKind::Bf16,
                ..
            }
        )
    }

    /// A pointer to the element `place` names.
    pub(super) fn pointer(&self, place: &Place) -> Result<Word, LowerError> {
        let t = self.place_ty(place);
        match place {
            Place::Logical { buffer, coords } if self.kc.params.is_some() || coords.len() == 1 => {
                let idx = match &self.kc.params {
                    Some(p) => self.view_offset(p, *buffer, coords)?,
                    None => self.kc.expr(&coords[0])?,
                };
                let zero = self.kc.u32_const(0);
                let mut e = self.kc.em.borrow_mut();
                let ptr_t = e.b.type_pointer(None, StorageClass::StorageBuffer, t);
                let base = self.kc.bufs[usize::try_from(*buffer).expect("buffer id fits usize")];
                lo(e.b.access_chain(ptr_t, None, base, [zero, idx]))
            }
            Place::Alloc { alloc, index } => {
                let idx = self.kc.expr(index)?;
                let slot = usize::try_from(*alloc).expect("alloc id fits usize");
                let class = match self.kc.kernel.allocs[slot].space {
                    MemorySpace::Private => StorageClass::Private,
                    _ => StorageClass::Workgroup,
                };
                let mut e = self.kc.em.borrow_mut();
                let ptr_t = e.b.type_pointer(None, class, t);
                let base = self.kc.allocs[slot];
                lo(e.b.access_chain(ptr_t, None, base, [idx]))
            }
            other => Err(refuse(
                self.kc.kernel,
                format!("place {other:?} is not lowered (v1: one-coordinate global or shared)"),
            )),
        }
    }

    fn load_stmt(&self, local: u32, place: &Place) -> Result<(), LowerError> {
        if let Some(raw) = self.raw(place)? {
            let mut e = self.kc.em.borrow_mut();
            let mut v = lo(e.b.load(raw.stored, None, raw.ptr, None, []))?;
            if raw.value != raw.stored {
                v = lo(e.b.bitcast(raw.value, None, v))?;
            }
            drop(e);
            return self.kc.store_local(local, v);
        }
        let ptr = self.pointer(place)?;
        let t = self.place_ty(place);
        let mut v = lo(self.kc.em.borrow_mut().b.load(t, None, ptr, None, []))?;
        if self.bf16_element(place) {
            v = self.kc.em.borrow_mut().widen_bf16(v)?;
        }
        self.kc.store_local(local, v)
    }

    fn store_stmt(&self, place: &Place, value: &ScalarExpr) -> Result<(), LowerError> {
        if let Some(raw) = self.raw(place)? {
            let mut v = self.kc.expr(value)?;
            let mut e = self.kc.em.borrow_mut();
            if raw.value != raw.stored {
                v = lo(e.b.bitcast(raw.stored, None, v))?;
            }
            return lo(e.b.store(raw.ptr, v, None, []));
        }
        let ptr = self.pointer(place)?;
        let mut v = self.kc.expr(value)?;
        if self.bf16_element(place) {
            v = self.kc.em.borrow_mut().narrow_bf16(v)?;
        }
        lo(self.kc.em.borrow_mut().b.store(ptr, v, None, []))
    }
}

/// `Barrier` and `Fence`.
struct Barriers<'a, 'k> {
    kc: &'a Kc<'k>,
}

impl Barriers<'_, '_> {
    /// `OpControlBarrier` at `scope` ordering workgroup and buffer memory.
    fn barrier(&self, scope: SpvScope) -> Result<(), LowerError> {
        let sem = MemorySemantics::ACQUIRE_RELEASE
            | MemorySemantics::WORKGROUP_MEMORY
            | MemorySemantics::UNIFORM_MEMORY;
        let (s, m) = (
            self.kc.u32_const(scope as u32),
            self.kc.u32_const(scope as u32),
        );
        let sem = self.kc.u32_const(sem.bits());
        lo(self.kc.em.borrow_mut().b.control_barrier(s, m, sem))
    }

    /// `OpMemoryBarrier` at `scope` with `order` (`SeqCst` collapses to `AcquireRelease`).
    fn fence(&self, scope: Scope, order: MemoryOrder) -> Result<(), LowerError> {
        let spv = match scope {
            Scope::Subgroup => SpvScope::Subgroup,
            Scope::Block => SpvScope::Workgroup,
            Scope::Device => SpvScope::Device,
            other => {
                return Err(refuse(
                    self.kc.kernel,
                    format!("a fence at scope {other:?} is not lowered"),
                ));
            }
        };
        let ord = match order {
            MemoryOrder::Acquire => MemorySemantics::ACQUIRE,
            MemoryOrder::Release => MemorySemantics::RELEASE,
            MemoryOrder::AcqRel | MemoryOrder::SeqCst => MemorySemantics::ACQUIRE_RELEASE,
            other => {
                return Err(refuse(
                    self.kc.kernel,
                    format!("a {other:?} fence is not lowered"),
                ));
            }
        };
        let sem = ord | MemorySemantics::WORKGROUP_MEMORY | MemorySemantics::UNIFORM_MEMORY;
        let (s, sem) = (self.kc.u32_const(spv as u32), self.kc.u32_const(sem.bits()));
        lo(self.kc.em.borrow_mut().b.memory_barrier(s, sem))
    }

    /// `Barrier` (block or subgroup, full) and `Fence`.
    fn sync(&self, s: &Stmt) -> Result<(), LowerError> {
        match s {
            Stmt::Barrier {
                scope: Scope::Block,
                kind: BarrierKind::Full,
            } => self.barrier(SpvScope::Workgroup),
            Stmt::Barrier {
                scope: Scope::Subgroup,
                kind: BarrierKind::Full,
            } => self.barrier(SpvScope::Subgroup),
            Stmt::Fence { scope, order } => self.fence(*scope, *order),
            other => Err(refuse(
                self.kc.kernel,
                format!(
                    "`Stmt::{}` at this scope or kind is not lowered (v1: full Barrier at block or subgroup scope)",
                    stmt_name(other)
                ),
            )),
        }
    }
}

/// A scalar parameter is a specialization constant: its local takes that value at entry.
fn init_spec_locals(m: &mut Module, locals: &[Word]) -> Result<(), LowerError> {
    for &(local, spec) in &m.specs {
        let v = if m.t == m.u32_t {
            spec
        } else if m.fam.is_wide() {
            lo(m.b.u_convert(m.t, None, spec))?
        } else {
            lo(m.b.bitcast(m.t, None, spec))?
        };
        let var = locals[usize::try_from(local).expect("local id fits usize")];
        lo(m.b.store(var, v, None, []))?;
    }
    Ok(())
}

/// A viewed kernel's scalar parameters: each local takes its params-block field at entry.
fn init_param_locals(kernel: &KernelFn, m: &mut Module, locals: &[Word]) -> Result<(), LowerError> {
    let Some(params) = &m.params else {
        return Ok(());
    };
    for (i, p) in kernel.params.iter().enumerate() {
        if let ParamKind::Scalar { local, .. } = p.kind {
            let v = params.load(&mut m.b, m.u32_t, &format!("p{i}"))?;
            let var = locals[usize::try_from(local).expect("local id fits usize")];
            lo(m.b.store(var, v, None, []))?;
        }
        if let ParamKind::Struct { fields } = &p.kind {
            for (k, f) in fields.iter().enumerate() {
                let v = params.load(&mut m.b, m.u32_t, &format!("p{i}_{k}"))?;
                let var = locals[usize::try_from(f.local).expect("local id fits usize")];
                lo(m.b.store(var, v, None, []))?;
            }
        }
    }
    Ok(())
}

/// Declare one function-scope variable of each type in the block just opened.
fn declare_locals(b: &mut rspirv::dr::Builder, types: &[Word]) -> Vec<Word> {
    types
        .iter()
        .map(|&ty| {
            let ptr = b.type_pointer(None, StorageClass::Function, ty);
            b.variable(ptr, None, StorageClass::Function, None)
        })
        .collect()
}

/// Open the entry function and declare one function-scope variable per local, then build the
/// statement emitter over the module.
fn begin_body<'k>(
    kernel: &'k KernelFn,
    mut m: Module,
    block: [u32; 3],
    grid: [u32; 3],
) -> Result<(Kc<'k>, Word), LowerError> {
    let zero_u32 = m.b.constant_bit32(m.u32_t, 0);
    let main =
        lo(m.b.begin_function(m.void, None, FunctionControl::NONE, m.fn_ty))?;
    lo(m.b.begin_block(None))?;
    let local_ty: Vec<Word> = kernel
        .locals
        .iter()
        .map(|l| match Family::of(l.elem) {
            _ if l.lanes > 1 => m.b.type_vector(m.t, u32::from(l.lanes)),
            Some(f) if f != m.fam => crate::skeleton::element_type(&mut m.b, f, m.u32_t),
            _ => m.t,
        })
        .collect();
    let locals = declare_locals(&mut m.b, &local_ty);
    init_spec_locals(&mut m, &locals)?;
    init_param_locals(kernel, &mut m, &locals)?;
    let em = RefCell::new(Em {
        b: m.b,
        fam: m.fam,
        dtype: kernel.compute,
        glsl: m.glsl,
        t: m.t,
        boolean: m.boolean,
        io: PlanIo {
            zero_u32,
            inputs: Vec::new(),
            index: zero_u32,
        },
        temps: Temps::default(),
        strict: true,
        int_leaves: m.params.is_some()
            || check::has_wide_index(kernel, m.fam)
            || check::has_other_sign(kernel, m.fam),
        rte: Rte::default(),
    });
    let kc = Kc {
        kernel,
        em,
        builtins: Builtins {
            u32_t: m.u32_t,
            vec3: m.vec3,
            local_id: m.local_id,
            group_id: m.group_id,
            subgroup: m.subgroup,
            block,
            grid,
        },
        params: m.params,
        bufs: m.bufs,
        buf_elem: m.buf_elem,
        local_ty,
        allocs: m.allocs,
        locals,
        loops: RefCell::new(Vec::new()),
        declared: atomic::Declared::default(),
        calls: None,
    };
    Ok((kc, main))
}

/// Lower `kernel` to a SPIR-V module, or say why this slice cannot.
pub(crate) fn lower(kernel: &KernelFn) -> Result<GeneratedKernel, LowerError> {
    let (fam, block, grid) = check_scope(kernel)?;
    let (kc, main) = begin_body(kernel, declare(kernel, fam), block, grid)?;
    finish(kernel, kc, main, block, None)
}

/// Lower the entry's body into the open function `main`, then the device functions of `module`, and assemble.
fn finish(
    kernel: &KernelFn,
    kc: Kc<'_>,
    main: Word,
    block: [u32; 3],
    instances: Option<&[KernelFn]>,
) -> Result<GeneratedKernel, LowerError> {
    let mut kc = kc;
    let ended = kc.block(&kernel.body)?;
    {
        let mut e = kc.em.borrow_mut();
        if !ended {
            lo(e.b.ret())?;
        }
        lo(e.b.end_function())?;
    }
    if let Some(instances) = instances {
        kc.functions(instances)?;
    }
    let mut interface = vec![kc.builtins.local_id, kc.builtins.group_id];
    interface.extend(kc.builtins.subgroup.into_iter().flatten());
    let mut e = kc.em.into_inner();
    e.b.entry_point(ExecutionModel::GLCompute, main, &kernel.name, interface);
    e.b.execution_mode(main, ExecutionMode::LocalSize, block);
    let fam = e.fam;
    if fam.is_float() {
        // The oracle is IEEE: denormals honoured, NaN/Inf/signed zero propagated. Declared at every
        // float width the kernel uses (its compute dtype, and an `F64` buffer or local in an `F32`
        // kernel); a device that cannot honour them must refuse the pipeline (see
        // `required_features`).
        for width in check::float_widths(kernel, fam) {
            e.b.execution_mode(main, ExecutionMode::DenormPreserve, [width]);
            e.b.execution_mode(main, ExecutionMode::SignedZeroInfNanPreserve, [width]);
        }
        e.rte.declare(&mut e.b, main);
    }
    let mut module = e.b.module();
    if fam.is_float() {
        no_contraction(&mut module);
    }
    declare_int64(&mut module);
    declare_fma(&mut module);
    let source = module.disassemble();
    let words = module.assemble();
    let generated = GeneratedKernel::new(kernel.name.clone(), source).with_words(words);
    Ok(if check::viewed(kernel) {
        generated.with_interface(views::interface(kernel))
    } else {
        generated
    })
}
