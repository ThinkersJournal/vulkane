// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Sample` of a rank-1 buffer: one or two loads and the weights, computed in shader arithmetic.
//!
//! The extent is `OpArrayLength` of the buffer's bound range, so the caller binds exactly the buffer's elements, at
//! least one. A coordinate past the 32-bit integer range reads some element of the buffer, not necessarily the one the
//! CPU oracle reads; so does one that is not finite, which the oracle traps.

use rspirv::spirv::{StorageClass, Word};
use unpopped::backend::LowerError;
use unpopped::kernel::{ParamKind, SampleAddress, SampleFilter, Stmt};
use unpopped_vocab::ElementKind;

use super::{Kc, refuse};
use crate::ops::{GLOp, lo};

/// The widest range of floats that converts to a 32-bit integer and leaves room to add one.
const INT_RANGE: f64 = 2_147_483_520.0;

/// The buffer being sampled and its length.
struct Texels {
    variable: Word,
    int: Word,
    length: Word,
    wrap: bool,
}

impl Kc<'_> {
    pub(super) fn sample(&self, s: &Stmt) -> Result<(), LowerError> {
        let Stmt::Sample {
            local,
            buffer,
            coords,
            filter,
            address,
            layer,
        } = s
        else {
            unreachable!("`stmt` routes only `Sample` here");
        };
        if layer.is_some() {
            return Err(refuse(self.kernel, "a layered `Sample` is not lowered"));
        }
        let slot = usize::try_from(*buffer).expect("buffer id fits usize");
        let rank1 = matches!(
            self.kernel.params.get(slot).map(|p| &p.kind),
            Some(ParamKind::Buffer { rank: Some(1), .. })
        );
        let [coord] = coords.as_slice() else {
            return Err(refuse(
                self.kernel,
                "a `Sample` of a rank-2 buffer is not lowered",
            ));
        };
        if !rank1
            || self.params.is_some()
            || self.calls.is_some()
            || self.kernel.compute != ElementKind::F32
        {
            return Err(refuse(
                self.kernel,
                "`Sample` is lowered for a rank-1 buffer of an `F32` kernel with no strided view and no device calls",
            ));
        }
        let coord = self.expr(coord)?;
        let linear = match filter {
            SampleFilter::Nearest => false,
            SampleFilter::Linear => true,
            _ => return Err(refuse(self.kernel, "this `Sample` filter is not lowered")),
        };
        let wrap = match address {
            SampleAddress::Clamp => false,
            SampleAddress::Wrap => true,
            _ => {
                return Err(refuse(
                    self.kernel,
                    "this `Sample` address mode is not lowered",
                ));
            }
        };
        let (f32_t, u32_t) = (self.t(), self.builtins.u32_t);
        let (at, floor, texels, i) = {
            let mut e = self.em.borrow_mut();
            let at = if linear {
                let half = e.fconst(0.5);
                lo(e.b.f_sub(f32_t, None, coord, half))?
            } else {
                coord
            };
            let floor = e.gl_on(f32_t, GLOp::Floor, &[at])?;
            let int = e.b.type_int(32, 1);
            let variable = self.bufs[slot];
            let length = lo(e.b.array_length(u32_t, None, variable, 0))?;
            let length = lo(e.b.bitcast(int, None, length))?;
            let (low, high) = (e.fconst(-INT_RANGE), e.fconst(INT_RANGE));
            let safe = e.gl_on(f32_t, GLOp::FClamp, &[floor, low, high])?;
            let i = lo(e.b.convert_f_to_s(int, None, safe))?;
            let texels = Texels {
                variable,
                int,
                length,
                wrap,
            };
            (at, floor, texels, i)
        };
        if !linear {
            let texel = texels.texel(self, i)?;
            return self.store_local(*local, texel);
        }
        let (t, rest, next) = {
            let mut e = self.em.borrow_mut();
            let t = lo(e.b.f_sub(f32_t, None, at, floor))?;
            let one = e.fconst(1.0);
            let rest = lo(e.b.f_sub(f32_t, None, one, t))?;
            let step = e.b.constant_bit32(texels.int, 1);
            let next = lo(e.b.i_add(texels.int, None, i, step))?;
            (t, rest, next)
        };
        let first = texels.texel(self, i)?;
        let second = texels.texel(self, next)?;
        let sum = {
            let mut e = self.em.borrow_mut();
            let first = lo(e.b.f_mul(f32_t, None, first, rest))?;
            let second = lo(e.b.f_mul(f32_t, None, second, t))?;
            lo(e.b.f_add(f32_t, None, first, second))?
        };
        self.store_local(*local, sum)
    }
}

impl Texels {
    /// The element `i` addresses, `i` brought into the buffer by the address mode.
    fn texel(&self, kc: &Kc<'_>, i: Word) -> Result<Word, LowerError> {
        let zero = kc.u32_const(0);
        let f32_t = kc.t();
        let mut e = kc.em.borrow_mut();
        let int = self.int;
        // Wrap is `rem_euclid` with no negative operand to the remainder: `s` is all ones for a negative `i`, else
        // zero.
        let index = if self.wrap {
            let shift = e.b.constant_bit32(int, 31);
            let s = lo(e.b.shift_right_arithmetic(int, None, i, shift))?;
            let j = lo(e.b.bitwise_xor(int, None, i, s))?;
            let r = lo(e.b.s_rem(int, None, j, self.length))?;
            let flipped = lo(e.b.bitwise_xor(int, None, s, r))?;
            let add = lo(e.b.bitwise_and(int, None, self.length, s))?;
            lo(e.b.i_add(int, None, flipped, add))?
        } else {
            let (low, one) = (e.b.constant_bit32(int, 0), e.b.constant_bit32(int, 1));
            let last = lo(e.b.i_sub(int, None, self.length, one))?;
            e.gl_on(int, GLOp::SClamp, &[i, low, last])?
        };
        let ptr_t = e.b.type_pointer(None, StorageClass::StorageBuffer, f32_t);
        let ptr = lo(e.b.access_chain(ptr_t, None, self.variable, [zero, index]))?;
        lo(e.b.load(f32_t, None, ptr, None, []))
    }
}
