// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Cast` between `F32` and the OCP FP8 formats `Fp8E4M3FN` and `Fp8E5M2`, as `unpopped`'s reference converts them
//! (`cast_ref.rs`, 0.69.1). A value is held as its 8 bits; both directions work on the bit patterns with integer
//! instructions, so no float control or rounding mode of the device decides a result.
//!
//! - **to `F32`** is exact. A NaN code gives the quiet `f32` NaN of its sign.
//! - **from `F32`** is `NearestEven` only. A value that rounds past the largest finite one (an infinity too) is, with
//!   `Wrap`, the NaN (`E4M3FN`, which has no infinity) or the infinity (`E5M2`) of its sign, and with `ClampFinite` the
//!   largest finite value. A NaN becomes the quiet NaN of its sign (`0x7F` in `E4M3FN`, `0x7E` in `E5M2`).

use rspirv::spirv::Word;
use unpopped::backend::{LowerError, Spelling};
use unpopped::ir::{CastSpec, RoundMode, Saturation};

use crate::cast::{Converter, declined, spelled};
use crate::family::Family;
use crate::ops::lo;

/// The layout of one format: mantissa bits, exponent bias, the largest finite magnitude code, and the magnitude codes
/// an unclamped overflow and a NaN give.
struct Format {
    mant: u32,
    bias: u32,
    max_finite: u32,
    overflow: u32,
    nan: u32,
}

const E4M3: Format = Format {
    mant: 3,
    bias: 7,
    max_finite: 0x7e,
    overflow: 0x7f,
    nan: 0x7f,
};
const E5M2: Format = Format {
    mant: 2,
    bias: 15,
    max_finite: 0x7b,
    overflow: 0x7c,
    nan: 0x7e,
};

fn format(f: Family) -> Format {
    if f == Family::Fp8E4M3 { E4M3 } else { E5M2 }
}

impl Converter<'_> {
    pub(crate) fn fp8_cast(
        &mut self,
        x: Word,
        src: Family,
        dst: Family,
        spec: CastSpec,
    ) -> Result<Spelling, LowerError> {
        if src.is_fp8() && dst == Family::F32 {
            return spelled(self.fp8_decode(x, src)?);
        }
        if src == Family::F32 && dst.is_fp8() {
            let clamp = match spec.sat {
                Saturation::Wrap => false,
                Saturation::ClampFinite => true,
                other => {
                    return declined(format!(
                        "an F32 to {:?} Cast with {other:?} is not lowered: only Wrap and ClampFinite are",
                        spec.to
                    ));
                }
            };
            if spec.round != RoundMode::NearestEven {
                return declined(format!(
                    "an F32 to {:?} Cast rounding {:?} is not lowered: only NearestEven is",
                    spec.to, spec.round
                ));
            }
            return spelled(self.fp8_encode(x, dst, clamp)?);
        }
        declined(format!(
            "a Cast {src:?} -> {dst:?} is not lowered: an FP8 value converts to and from F32 only"
        ))
    }

    fn word(&mut self, v: u32) -> Word {
        let u = self.em.b.type_int(32, 0);
        self.em.b.constant_bit32(u, v)
    }

    /// The `f32` with the value of the 8 bits `x`.
    fn fp8_decode(&mut self, x: Word, from: Family) -> Result<Word, LowerError> {
        let f = format(from);
        let (u, bl) = (self.em.b.type_int(32, 0), self.em.boolean);
        let float = self.em.b.type_float(32, None);
        let code = lo(self.em.b.u_convert(u, None, x))?;
        let (seven_f, eighty) = (self.word(0x7f), self.word(0x80));
        let mag = lo(self.em.b.bitwise_and(u, None, code, seven_f))?;
        let sign = lo(self.em.b.bitwise_and(u, None, code, eighty))?;
        let up = self.word(24);
        let sign = lo(self.em.b.shift_left_logical(u, None, sign, up))?;
        // Normal: shift the fields into place and move the exponent to `f32`'s bias.
        let (shift, rebias) = (self.word(23 - f.mant), self.word((127 - f.bias) << 23));
        let shifted = lo(self.em.b.shift_left_logical(u, None, mag, shift))?;
        let normal = lo(self.em.b.i_add(u, None, shifted, rebias))?;
        // Subnormal and zero: the magnitude counts units of 2^(1 - bias - mant), a normal `f32`, so exact.
        let unit = self
            .em
            .b
            .constant_bit32(float, (127 + 1 - f.bias - f.mant) << 23);
        let count = lo(self.em.b.convert_u_to_f(float, None, mag))?;
        let small = lo(self.em.b.f_mul(float, None, count, unit))?;
        let small = lo(self.em.b.bitcast(u, None, small))?;
        let first_normal = self.word(1 << f.mant);
        let is_small = lo(self.em.b.u_less_than(bl, None, mag, first_normal))?;
        let finite = lo(self.em.b.select(u, None, is_small, small, normal))?;
        // Specials: above the largest finite code is a NaN, except `E5M2`'s infinity.
        let (nan, max) = (self.word(0x7fc0_0000), self.word(f.max_finite));
        let special = lo(self.em.b.u_greater_than(bl, None, mag, max))?;
        let mut r = lo(self.em.b.select(u, None, special, nan, finite))?;
        if from == Family::Fp8E5M2 {
            let (inf_code, inf) = (self.word(f.overflow), self.word(0x7f80_0000));
            let is_inf = lo(self.em.b.i_equal(bl, None, mag, inf_code))?;
            r = lo(self.em.b.select(u, None, is_inf, inf, r))?;
        }
        let signed = lo(self.em.b.bitwise_or(u, None, r, sign))?;
        lo(self.em.b.bitcast(float, None, signed))
    }

    /// The 8 bits of the `f32` value `x` rounded to `to`, ties to even.
    fn fp8_encode(&mut self, x: Word, to: Family, clamp: bool) -> Result<Word, LowerError> {
        let f = format(to);
        let (u, bl) = (self.em.b.type_int(32, 0), self.em.boolean);
        let byte = self.em.b.type_int(8, 0);
        let bits = lo(self.em.b.bitcast(u, None, x))?;
        let (abs, one) = (self.word(0x7fff_ffff), self.word(1));
        let a = lo(self.em.b.bitwise_and(u, None, bits, abs))?;
        let (up, eighty) = (self.word(24), self.word(0x80));
        let top = lo(self.em.b.shift_right_logical(u, None, bits, up))?;
        let sign = lo(self.em.b.bitwise_and(u, None, top, eighty))?;
        // Normal: add just under half a unit, plus one when the kept low bit is odd, cut, and move the bias.
        let cut = 23 - f.mant;
        let (shift, half) = (self.word(cut), self.word((1 << (cut - 1)) - 1));
        let kept = lo(self.em.b.shift_right_logical(u, None, a, shift))?;
        let odd = lo(self.em.b.bitwise_and(u, None, kept, one))?;
        let bumped = lo(self.em.b.i_add(u, None, a, half))?;
        let bumped = lo(self.em.b.i_add(u, None, bumped, odd))?;
        let rounded = lo(self.em.b.shift_right_logical(u, None, bumped, shift))?;
        let rebias = self.word((127 - f.bias) << f.mant);
        let normal = lo(self.em.b.i_sub(u, None, rounded, rebias))?;
        // Subnormal: the significand over the unit 2^(1 - bias - mant), rounded the same way. A shift of 25 or more
        // leaves nothing of a 24-bit significand, so the count stops there (an `f32` subnormal lands here too).
        let (mant_mask, implicit) = (self.word(0x7f_ffff), self.word(0x80_0000));
        let low = lo(self.em.b.bitwise_and(u, None, a, mant_mask))?;
        let sig = lo(self.em.b.bitwise_or(u, None, low, implicit))?;
        let twenty_three = self.word(23);
        let exp = lo(self.em.b.shift_right_logical(u, None, a, twenty_three))?;
        let base = self.word(151 - f.bias - f.mant);
        // Wraps for a large exponent, where this arm is not selected.
        let far = lo(self.em.b.i_sub(u, None, base, exp))?;
        let most = self.word(25);
        let over = lo(self.em.b.u_greater_than(bl, None, far, most))?;
        let n = lo(self.em.b.select(u, None, over, most, far))?;
        let n_less = lo(self.em.b.i_sub(u, None, n, one))?;
        let unit_half = lo(self.em.b.shift_left_logical(u, None, one, n_less))?;
        let under_half = lo(self.em.b.i_sub(u, None, unit_half, one))?;
        let kept = lo(self.em.b.shift_right_logical(u, None, sig, n))?;
        let odd = lo(self.em.b.bitwise_and(u, None, kept, one))?;
        let bumped = lo(self.em.b.i_add(u, None, sig, under_half))?;
        let bumped = lo(self.em.b.i_add(u, None, bumped, odd))?;
        let small = lo(self.em.b.shift_right_logical(u, None, bumped, n))?;
        let first_normal = self.word((128 - f.bias) << 23);
        let is_small = lo(self.em.b.u_less_than(bl, None, a, first_normal))?;
        let code = lo(self.em.b.select(u, None, is_small, small, normal))?;
        // Overflow, then NaN.
        let max = self.word(f.max_finite);
        let past = self.word(if clamp { f.max_finite } else { f.overflow });
        let is_past = lo(self.em.b.u_greater_than(bl, None, code, max))?;
        let code = lo(self.em.b.select(u, None, is_past, past, code))?;
        let (inf, quiet) = (self.word(0x7f80_0000), self.word(f.nan));
        let is_nan = lo(self.em.b.u_greater_than(bl, None, a, inf))?;
        let code = lo(self.em.b.select(u, None, is_nan, quiet, code))?;
        let signed = lo(self.em.b.bitwise_or(u, None, code, sign))?;
        lo(self.em.b.u_convert(byte, None, signed))
    }
}
