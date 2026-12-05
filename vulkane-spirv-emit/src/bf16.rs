// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Bf16` as a kernel compute dtype (ROADMAP 8e). `SPV_KHR_bfloat16` allows no `OpFAdd` or `OpFMul` on a bfloat16, and
//! leaves the rounding of an `f32` to bfloat16 `OpFConvert` to the client API, so neither is used: a buffer element is
//! its 16 bits, a value is the `f32` with those bits on top (exact), and the result of every operation that can round is
//! rounded back to bfloat16, ties to even, with integer instructions. For `+`, `-` and `*` of bfloat16 values, rounding
//! through `f32` (24 significant bits, at least 2 * 8 + 2) gives the correctly rounded bfloat16 result; the module
//! declares `RoundingModeRTE` at 32 bits for the first of the two roundings. A bfloat16 subnormal is an `f32`
//! subnormal, so `DenormPreserve 32` is what keeps it.

use rspirv::spirv::Word;
use unpopped::backend::LowerError;

use crate::family::Family;
use crate::ops::{Em, lo};

/// The canonical quiet NaN: a NaN payload held only in the low 16 bits would be cut to an infinity by a store.
const NAN: u32 = 0x7fc0_0000;

/// Whether `v` is exactly a bfloat16 value (NaN is not: its payload cannot be carried through an `f64` literal).
pub(crate) fn exact(v: f64) -> bool {
    let single = v as f32;
    f64::from(single) == v && single.to_bits() & 0xffff == 0
}

impl Em {
    /// `x` rounded to bfloat16 in a `Bf16` kernel; unchanged at every other dtype.
    pub(crate) fn round_if_bf16(&mut self, x: Word) -> Result<Word, LowerError> {
        if self.fam != Family::Bf16 {
            return Ok(x);
        }
        self.rte[1] = true;
        let (u, bl) = (self.b.type_int(32, 0), self.boolean);
        let one = self.b.constant_bit32(u, 1);
        let sixteen = self.b.constant_bit32(u, 16);
        let below_half = self.b.constant_bit32(u, 0x7fff);
        let top = self.b.constant_bit32(u, 0xffff_0000);
        let nan = self.b.constant_bit32(u, NAN);
        let bits = lo(self.b.bitcast(u, None, x))?;
        // Add just under half a unit, plus one when the kept low bit is odd, then cut: ties go to even. The carry
        // into the exponent is the next binade, and past the largest finite value it is infinity.
        let high = lo(self.b.shift_right_logical(u, None, bits, sixteen))?;
        let odd = lo(self.b.bitwise_and(u, None, high, one))?;
        let bumped = lo(self.b.i_add(u, None, bits, below_half))?;
        let bumped = lo(self.b.i_add(u, None, bumped, odd))?;
        let cut = lo(self.b.bitwise_and(u, None, bumped, top))?;
        let is_nan = lo(self.b.is_nan(bl, None, x))?;
        let r = lo(self.b.select(u, None, is_nan, nan, cut))?;
        lo(self.b.bitcast(self.t, None, r))
    }

    /// The `f32` value of the 16 bits `x`.
    pub(crate) fn widen_bf16(&mut self, x: Word) -> Result<Word, LowerError> {
        let u = self.b.type_int(32, 0);
        let sixteen = self.b.constant_bit32(u, 16);
        let wide = lo(self.b.u_convert(u, None, x))?;
        let high = lo(self.b.shift_left_logical(u, None, wide, sixteen))?;
        lo(self.b.bitcast(self.t, None, high))
    }

    /// The 16 bits of `x`, a value that is already a bfloat16.
    pub(crate) fn narrow_bf16(&mut self, x: Word) -> Result<Word, LowerError> {
        let (u, half) = (self.b.type_int(32, 0), self.b.type_int(16, 0));
        let sixteen = self.b.constant_bit32(u, 16);
        let bits = lo(self.b.bitcast(u, None, x))?;
        let high = lo(self.b.shift_right_logical(u, None, bits, sixteen))?;
        lo(self.b.u_convert(half, None, high))
    }
}

#[cfg(test)]
mod tests {
    use super::exact;

    #[test]
    fn only_values_with_eight_significant_bits_are_exact() {
        assert!(exact(1.0) && exact(1.007_812_5) && exact(-0.0) && exact(f64::INFINITY));
        assert!(!exact(1.003_906_25) && !exact(0.1) && !exact(f64::NAN) && !exact(1e300));
    }
}
