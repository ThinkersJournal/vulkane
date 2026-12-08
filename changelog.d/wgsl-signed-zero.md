kind: WGSL `Max`/`Min` signed-zero limit documented; oracle fixed on NVIDIA
---
`vulkane-wgsl-emit`'s device oracle failed on an NVIDIA GeForce RTX 4070 in two cells: `Max(-0, +0)` and `Min(+0, -0)` returned
the second operand's zero. WGSL (§15.7.2) lets an implementation ignore the sign of a zero, and WGSL text cannot request
`SignedZeroInfNanPreserve`, so the oracle now accepts either zero on exactly those rows. The emitted text is unchanged, and the
"`a` on ties" rule is documented as not guaranteed between `+0` and `-0`. The SPIR-V emitter's oracle is not changed.

Behaviour note on 0.43.0 (#232): in published versions 0.30.1 through 0.42.5, a kernel that loaded or stored a packed local whole could be lowered to move only lane 0, with no error. Since 0.43.0 the emitters refuse such a kernel by name. If you lowered one with an earlier version, lower it again with 0.43.0 or later and move each lane explicitly.
