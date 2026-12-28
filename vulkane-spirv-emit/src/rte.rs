// SPDX-License-Identifier: MIT OR Apache-2.0
//! The rounding mode a kernel's conversions need, gathered while lowering and declared once.

use rspirv::dr::Builder;
use rspirv::spirv::{Capability, Word};

use crate::family::Family;

/// The widths (16, 32, 64 bits) at which a conversion needs `RoundingModeRTE`.
#[derive(Default)]
pub(crate) struct Rte([bool; 3]);

impl Rte {
    /// Record that a conversion needs the device to round to nearest even at `dst`'s width.
    pub(crate) fn need(&mut self, dst: Family) {
        self.0[match dst.bits() {
            16 => 0,
            32 => 1,
            _ => 2,
        }] = true;
    }

    /// The capabilities a kernel that did rounding conversions needs, declared once at the end.
    pub(crate) fn declare(&self, b: &mut Builder, main: Word) {
        use rspirv::spirv::ExecutionMode;
        for (i, width) in [16u32, 32, 64].into_iter().enumerate() {
            if self.0[i] {
                b.capability(Capability::RoundingModeRTE);
                b.execution_mode(main, ExecutionMode::RoundingModeRTE, [width]);
            }
        }
    }
}
