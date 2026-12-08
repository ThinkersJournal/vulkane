kind: GLSL integer<->half casts; WGSL signed-zero limit documented; internal census cleanups
---
`vulkane-wgsl-emit`'s device oracle failed on an NVIDIA GeForce RTX 4070 in two cells: `Max(-0, +0)` and `Min(+0, -0)` returned
the second operand's zero. WGSL (§15.7.2) lets an implementation ignore the sign of a zero, and WGSL text cannot request
`SignedZeroInfNanPreserve`, so the oracle now accepts either zero on exactly those rows. The emitted text is unchanged, and the
"`a` on ties" rule is documented as not guaranteed between `+0` and `-0`. The SPIR-V emitter's oracle is not changed.

Behaviour note on 0.43.0 (#232): in published versions 0.30.1 through 0.42.5, a kernel that loaded or stored a packed local whole could be lowered to move only lane 0, with no error. Since 0.43.0 the emitters refuse such a kernel by name. If you lowered one with an earlier version, lower it again with 0.43.0 or later and move each lane explicitly.

**GLSL lowers `Cast` between `F16` and `I32`/`U32` in an `F16` kernel (ROADMAP 8e).** Integer to half rounds to nearest even and goes through `float`: the harness device rounded a direct conversion toward zero despite `RoundingModeRTE` 16. Half to integer rounds per the mode, maps NaN to 0 and clamps. `vulkane-kernel-text` accepts these casts in an `F16` kernel; `vulkane-msl-emit` tests are unchanged and pass. Half<->`F32` stays declined in GLSL (one float width per kernel). Verified on a device through glslang, per case with its mutant; the direct conversion failed first.

ROADMAP 9b (MOD-008): `Pass::no` in `vulkane-kernel-text` and `val` in `vulkane-test-support` are inlined. No behaviour or API change.
ROADMAP 9b (MOD-004): the allocator's budget-pressure callback state and evaluation move to a private `PressureMonitor` type. No behaviour or API change.
