// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Mma` for one atom: the dense `m16n8k16` half-in, `f32`-accumulate atom on a block of exactly 32 threads,
//! lowered through one 16 x 16 x 16 subgroup cooperative matrix multiply-accumulate (`VK_KHR_cooperative_matrix`).
//!
//! Each lane's fragments live in `Private` arrays. The lowering moves them through four `Workgroup` tiles
//! (`mma{n}_a`, `_b`, `_c`, `_d`: 16 x 16, column-major) by the atom's own id maps (`MmaAtom::id`, tabled as
//! `mma{n}_ida`, `_idb`, `_idc`, lane-major), so the layout is the atom's and no layout is written here:
//!
//! 1. every lane writes its A (8 values), B (4) and C (4) fragment values to the tile cell its id names, and zeroes its
//!    share of the cells the atom does not cover (B and C are 16 x 8: the columns 8 to 15 of the 16 x 16 tiles);
//! 2. a block barrier, then three `OpCooperativeMatrixLoadKHR` (A, B, accumulator), one `OpCooperativeMatrixMulAddKHR`
//!    and one `OpCooperativeMatrixStoreKHR` to `_d`;
//! 3. a block barrier, every lane reads its D values back by the accumulator's ids (the columns 8 to 15 are never
//!    read), and a closing block barrier.
//!
//! The device must list the 16 x 16 x 16 half/`f32` subgroup shape and run subgroups of 32: the emitter cannot see the
//! device, so [`crate::mma_device_check`] is the host's check. Every other atom, a block that is not `[32, 1, 1]` and an
//! operand that is not the fragment array the atom needs are declined by name.

use std::cell::Cell;

use rspirv::spirv::{
    AddressingModel, Capability, MemoryModel, Scope as SpvScope, StorageClass, Word,
};
use unpopped::backend::LowerError;
use unpopped::exec::{Extent, MemorySpace};
use unpopped::kernel::{Block, KernelFn, Stmt};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind;

use super::{Barriers, Kc, refuse};
use crate::family::Family;
use crate::ops::lo;

/// The lanes of the atom and the threads of the block.
pub(crate) const LANES: u32 = 32;
/// The edge of the cooperative matrix tiles.
const EDGE: u32 = 16;
/// Cells of a tile.
const CELLS: u32 = EDGE * EDGE;
/// The `OpTypeCooperativeMatrixKHR` use operands.
const USE_A: u32 = 0;
const USE_B: u32 = 1;
const USE_ACC: u32 = 2;

/// The module-level ids of one `Mma` statement.
pub(super) struct Scratch {
    tiles: [Word; 4],
    ids: [Word; 3],
}

/// The `Mma` statements of `block`, in source order, at any depth of `If`, `For` and `While`.
fn collect<'a>(block: &'a Block, out: &mut Vec<&'a Stmt>) {
    for s in &block.0 {
        match s {
            Stmt::Mma { .. } => out.push(s),
            Stmt::If { then, els, .. } => {
                collect(then, out);
                collect(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect(body, out),
            _ => {}
        }
    }
}

/// Whether `atom` is the dense half-in, `f32`-accumulate `m16n8k16` atom.
fn dense_half(atom: &MmaAtom) -> bool {
    atom.dtypes() == (ElementKind::F16, ElementKind::F16, ElementKind::F32)
        && atom.dims(0) == (16, 16)
        && atom.dims(1) == (16, 8)
        && atom.dims(2) == (16, 8)
        && atom.lanes() == LANES
        && atom.values(0) == 8
        && atom.values(1) == 4
        && atom.values(2) == 4
        && atom.groups() == 1
        && !atom.is_sparse()
        && atom.block().is_none()
        && !atom.tf32_inputs()
        && atom.bit_op().is_none()
        && (0..3).all(|w| {
            (0..LANES)
                .all(|l| (0..atom.values(w)).all(|v| atom.id(w, l, v).is_some_and(|i| i < CELLS)))
        })
}

/// Decline every `Mma` this lowering does not cover, by name.
pub(super) fn check(kernel: &KernelFn, fam: Family) -> Result<(), LowerError> {
    let mut found = Vec::new();
    collect(&kernel.body, &mut found);
    for s in found {
        let Stmt::Mma {
            atom,
            a,
            b,
            c,
            d,
            extra,
        } = s
        else {
            continue;
        };
        let block = kernel.launch.as_ref().map(|l| l.block);
        if !matches!(fam, Family::F32 | Family::F16)
            || !dense_half(atom)
            || !extra.is_empty()
            || block != Some([LANES, 1, 1])
        {
            return Err(refuse(
                kernel,
                format!(
                    "Mma: no cooperative-matrix shape for this atom `{}` (only the dense half-in, f32-accumulate m16n8k16 atom on a block of exactly 32 threads in an F16 or F32 kernel lowers)",
                    atom.name()
                ),
            ));
        }
        for (slot, elem, need, what) in [
            (*a, ElementKind::F16, 8, "A"),
            (*b, ElementKind::F16, 4, "B"),
            (*c, ElementKind::F32, 4, "C"),
            (*d, ElementKind::F32, 4, "D"),
        ] {
            let ok = kernel.allocs.get(slot as usize).is_some_and(|decl| {
                decl.space == MemorySpace::Private
                    && decl.elem == elem
                    && matches!(decl.extent, Extent::Static(n) if n >= need)
            });
            if !ok {
                return Err(refuse(
                    kernel,
                    format!(
                        "Mma: the {what} fragment must be a static private array of {elem:?} with at least {need} elements"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Declare the tiles and id tables of every `Mma` of `kernel` (and the capability), once, at module level.
pub(super) fn declare(b: &mut rspirv::dr::Builder, kernel: &KernelFn, u32_t: Word) -> Vec<Scratch> {
    let mut found = Vec::new();
    collect(&kernel.body, &mut found);
    if found.is_empty() {
        return Vec::new();
    }
    b.capability(Capability::CooperativeMatrixKHR);
    b.extension("SPV_KHR_cooperative_matrix");
    // A shader module that declares cooperative matrices must also declare the Vulkan memory model.
    b.capability(Capability::VulkanMemoryModel);
    b.extension("SPV_KHR_vulkan_memory_model");
    b.memory_model(AddressingModel::Logical, MemoryModel::VulkanKHR);
    let (f16, f32_t) = (b.type_float(16, None), b.type_float(32, None));
    let cells = b.constant_bit32(u32_t, CELLS);
    let (arr16, arr32) = (b.type_array(f16, cells), b.type_array(f32_t, cells));
    let (ptr16, ptr32) = (
        b.type_pointer(None, StorageClass::Workgroup, arr16),
        b.type_pointer(None, StorageClass::Workgroup, arr32),
    );
    let mut out = Vec::new();
    for (n, s) in found.iter().enumerate() {
        let Stmt::Mma { atom, .. } = s else {
            continue;
        };
        let mut tiles = [0; 4];
        for (i, (name, ptr)) in [("a", ptr16), ("b", ptr16), ("c", ptr32), ("d", ptr32)]
            .into_iter()
            .enumerate()
        {
            tiles[i] = b.variable(ptr, None, StorageClass::Workgroup, None);
            b.name(tiles[i], format!("mma{n}_{name}"));
        }
        let mut ids = [0; 3];
        for (w, name) in ["ida", "idb", "idc"].into_iter().enumerate() {
            let values = atom.values(w);
            let consts: Vec<Word> = (0..LANES)
                .flat_map(|l| (0..values).map(move |v| (l, v)))
                .map(|(l, v)| b.constant_bit32(u32_t, atom.id(w, l, v).expect("checked")))
                .collect();
            let len = b.constant_bit32(u32_t, LANES * values);
            let arr = b.type_array(u32_t, len);
            let init = b.constant_composite(arr, consts);
            let ptr = b.type_pointer(None, StorageClass::Private, arr);
            ids[w] = b.variable(ptr, None, StorageClass::Private, Some(init));
            b.name(ids[w], format!("mma{n}_{name}"));
        }
        out.push(Scratch { tiles, ids });
    }
    out
}

/// The next-`Mma` counter of a kernel.
pub(super) type Counter = Cell<usize>;

impl Kc<'_> {
    /// One `Stmt::Mma` over the fragment arrays `a`, `b`, `c`, `d`.
    pub(super) fn mma(&self, a: u32, b: u32, c: u32, d: u32) -> Result<(), LowerError> {
        if self.calls.is_some() {
            return Err(refuse(
                self.kernel,
                "Mma in a module with device calls is not lowered",
            ));
        }
        let n = self.mma_next.get();
        self.mma_next.set(n + 1);
        let Some(s) = self.mma.get(n) else {
            return Err(refuse(self.kernel, "Mma: no tiles were declared for it"));
        };
        let u32_t = self.builtins.u32_t;
        let u = |v: u32| self.u32_const(v);
        let (f16, f32_t) = {
            let mut e = self.em.borrow_mut();
            (e.b.type_float(16, None), e.b.type_float(32, None))
        };
        let lane = {
            let mut e = self.em.borrow_mut();
            let v =
                lo(e.b.load(self.builtins.vec3, None, self.builtins.local_id, None, []))?;
            lo(e.b.composite_extract(u32_t, None, v, [0u32]))?
        };
        let [tile_a, tile_b, tile_c, tile_d] = s.tiles;
        let (zero16, zero32) = {
            let mut e = self.em.borrow_mut();
            (e.b.constant_bit32(f16, 0), e.b.constant_bit32(f32_t, 0))
        };
        // The cell of a tile named by lane `lane`'s value `v` of table `which`.
        let mapped = |which: usize, per: u32, v: u32| -> Result<Word, LowerError> {
            let (per_c, v_c) = (u(per), u(v));
            let mut e = self.em.borrow_mut();
            let base = lo(e.b.i_mul(u32_t, None, lane, per_c))?;
            let flat = lo(e.b.i_add(u32_t, None, base, v_c))?;
            let ptr_t = e.b.type_pointer(None, StorageClass::Private, u32_t);
            let p = lo(e.b.access_chain(ptr_t, None, s.ids[which], [flat]))?;
            lo(e.b.load(u32_t, None, p, None, []))
        };
        // `tile[cell] = frag[v]`.
        let scatter = |tile: Word, tile_ty: Word, frag: u32, which: usize, per: u32, v: u32| {
            let cell = mapped(which, per, v)?;
            let slot = frag as usize;
            let v_c = u(v);
            let mut e = self.em.borrow_mut();
            let elem = self.alloc_elem[slot];
            let src_t = e.b.type_pointer(None, StorageClass::Private, elem);
            let src = lo(e.b.access_chain(src_t, None, self.allocs[slot], [v_c]))?;
            let value = lo(e.b.load(elem, None, src, None, []))?;
            let dst_t = e.b.type_pointer(None, StorageClass::Workgroup, tile_ty);
            let dst = lo(e.b.access_chain(dst_t, None, tile, [cell]))?;
            lo(e.b.store(dst, value, None, []))
        };
        for v in 0..8 {
            scatter(tile_a, f16, a, 0, 8, v)?;
        }
        for v in 0..4 {
            scatter(tile_b, f16, b, 1, 4, v)?;
            scatter(tile_c, f32_t, c, 2, 4, v)?;
        }
        // The cells of B and C past the atom's 16 x 8: columns 8 to 15, 128 cells, four per lane.
        for j in 0..4 {
            let at = u(CELLS / 2 + LANES * j);
            let mut e = self.em.borrow_mut();
            let cell = lo(e.b.i_add(u32_t, None, lane, at))?;
            for (tile, ty, zero) in [(tile_b, f16, zero16), (tile_c, f32_t, zero32)] {
                let pt = e.b.type_pointer(None, StorageClass::Workgroup, ty);
                let p = lo(e.b.access_chain(pt, None, tile, [cell]))?;
                lo(e.b.store(p, zero, None, []))?;
            }
        }
        let barriers = Barriers { kc: self };
        barriers.barrier(SpvScope::Workgroup)?;
        // Load, multiply-accumulate, store.
        let (scope, edge, layout, stride) = (u(SpvScope::Subgroup as u32), u(EDGE), u(1), u(EDGE));
        let (use_a, use_b, use_acc, zero) = (u(USE_A), u(USE_B), u(USE_ACC), u(0));
        {
            let mut e = self.em.borrow_mut();
            let ty_a =
                e.b.type_cooperative_matrix_khr(f16, scope, edge, edge, use_a);
            let ty_b =
                e.b.type_cooperative_matrix_khr(f16, scope, edge, edge, use_b);
            let ty_c =
                e.b.type_cooperative_matrix_khr(f32_t, scope, edge, edge, use_acc);
            let (p16, p32) = (
                e.b.type_pointer(None, StorageClass::Workgroup, f16),
                e.b.type_pointer(None, StorageClass::Workgroup, f32_t),
            );
            let mut load = |ty: Word, tile: Word, pt: Word| -> Result<Word, LowerError> {
                let p = lo(e.b.access_chain(pt, None, tile, [zero]))?;
                lo(e.b.cooperative_matrix_load_khr(ty, None, p, layout, Some(stride), None, []))
            };
            let ma = load(ty_a, tile_a, p16)?;
            let mb = load(ty_b, tile_b, p16)?;
            let mc = load(ty_c, tile_c, p32)?;
            let md =
                lo(e.b.cooperative_matrix_mul_add_khr(ty_c, None, ma, mb, mc, None))?;
            let pd = lo(e.b.access_chain(p32, None, tile_d, [zero]))?;
            lo(e.b.cooperative_matrix_store_khr(pd, md, layout, Some(stride), None, []))?;
        }
        barriers.barrier(SpvScope::Workgroup)?;
        // `frag[v] = d[cell]`: the accumulator's ids name the cells.
        for v in 0..4 {
            let cell = mapped(2, 4, v)?;
            let slot = d as usize;
            let v_c = u(v);
            let mut e = self.em.borrow_mut();
            let src_t = e.b.type_pointer(None, StorageClass::Workgroup, f32_t);
            let src = lo(e.b.access_chain(src_t, None, tile_d, [cell]))?;
            let value = lo(e.b.load(f32_t, None, src, None, []))?;
            let dst_t =
                e.b.type_pointer(None, StorageClass::Private, self.alloc_elem[slot]);
            let dst = lo(e.b.access_chain(dst_t, None, self.allocs[slot], [v_c]))?;
            lo(e.b.store(dst, value, None, []))?;
        }
        barriers.barrier(SpvScope::Workgroup)
    }
}
