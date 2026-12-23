// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::Sample` of a rank-1 buffer: one or two loads and the weights, computed in shader arithmetic.
//!
//! The extent is the length of the buffer's bound range ([`Dialect::array_length`]), so the caller binds exactly the
//! buffer's elements, at least one. A coordinate past the 32-bit integer range reads some element of the buffer, not
//! necessarily the one the CPU oracle reads; so does one that is not finite, which the oracle traps.

use unpopped::backend::LowerError;
use unpopped::kernel::{ParamKind, SampleAddress, SampleFilter, Stmt};
use unpopped_vocab::ElementKind::{F32, I32};

use super::W;
use crate::module;

/// The widest range of floats that converts to a 32-bit integer and leaves room to add one.
const INT_RANGE: f64 = 2_147_483_520.0;

impl W<'_> {
    pub(super) fn sample(&mut self, s: &Stmt) -> Result<(), LowerError> {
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
            return Err(self.no("a layered `Sample` is not lowered"));
        }
        let rank1 = matches!(
            self.kernel.params.get(*buffer as usize).map(|p| &p.kind),
            Some(ParamKind::Buffer { rank: Some(1), .. })
        );
        let [coord] = coords.as_slice() else {
            return Err(self.no("a `Sample` of a rank-2 buffer is not lowered"));
        };
        if !rank1 || self.sc.viewed || self.fns.is_some() || self.kernel.compute != F32 {
            return Err(self.no(
                "`Sample` is lowered for a rank-1 buffer of an `F32` kernel with no strided view and no device calls",
            ));
        }
        let name = module::bound(self.bind, *buffer).name();
        let (Some(len), Some(int)) = (self.d.array_length(&name), self.d.type_name(I32)) else {
            return Err(self.no("`Sample` needs a buffer's length, which has no spelling here"));
        };
        let (Some(half), Some(one), Some(low_end), Some(high_end)) = (
            self.d.lit_float(0.5),
            self.d.lit_float(1.0),
            self.d.lit_float(-INT_RANGE),
            self.d.lit_float(INT_RANGE),
        ) else {
            return Err(self.no("a float literal has no spelling here"));
        };
        let coord = self.expr(coord)?;
        let coord = self.pinned_elem(coord, F32)?;
        let linear = match filter {
            SampleFilter::Nearest => false,
            SampleFilter::Linear => true,
            _ => return Err(self.no("this `Sample` filter is not lowered")),
        };
        let wrap = match address {
            SampleAddress::Clamp => false,
            SampleAddress::Wrap => true,
            _ => return Err(self.no("this `Sample` address mode is not lowered")),
        };
        let at = if linear {
            self.pinned_elem(format!("({coord} - {half})"), F32)?
        } else {
            coord
        };
        let floor = self.pinned_elem(format!("floor({at})"), F32)?;
        let n = self.int_temp(&int, &len)?;
        let i = self.int_temp(
            &int,
            &format!("{int}(clamp({floor}, {low_end}, {high_end}))"),
        )?;
        let read = |w: &Self, i: &str| {
            // Wrap is `rem_euclid` with no negative operand to `%`: `s` is all ones for a negative `i`, else zero.
            let index = if wrap {
                let s = format!("({i} >> 31u)");
                format!("(({s} ^ (({i} ^ {s}) % {n})) + ({n} & {s}))")
            } else {
                format!("clamp({i}, 0, {n} - 1)")
            };
            w.d.index(&name, &index, true)
        };
        if !linear {
            let texel = read(self, &i);
            return self.emit(&format!("l{local} = {texel};"));
        }
        let t = self.pinned_elem(format!("({at} - {floor})"), F32)?;
        let rest = self.pinned_elem(format!("({one} - {t})"), F32)?;
        let next = self.int_temp(&int, &format!("({i} + 1)"))?;
        let first = read(self, &i);
        let first = self.pinned_elem(format!("({first} * {rest})"), F32)?;
        let second = read(self, &next);
        let second = self.pinned_elem(format!("({second} * {t})"), F32)?;
        let sum = self.pinned_elem(format!("({first} + {second})"), F32)?;
        self.emit(&format!("l{local} = {sum};"))
    }

    /// `value` held in an integer temporary.
    fn int_temp(&mut self, int: &str, value: &str) -> Result<String, LowerError> {
        let name = format!("p{}", self.pins);
        self.pins += 1;
        let decl = self.d.temp_typed(int, &name, value);
        self.emit(&decl)?;
        Ok(name)
    }
}
