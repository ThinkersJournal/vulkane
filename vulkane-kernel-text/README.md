# vulkane-kernel-text

The shared text walker for Vulkane's kernel emitters. Given an Unpopped kernel-layer `KernelFn` and a `Dialect`
(`vulkane-glsl-emit`, `vulkane-wgsl-emit`), it lowers integer kernels to shader source: buffers, static workgroup
arrays, locals, `Load`/`Store`, barriers and fences, and structured control flow. What a dialect cannot spell is a
typed `UnsupportedKernel` naming it, never an approximation. The NVIDIA-only statements of board 434 C are refused by
name before anything else.

## Declined by name (board 434 C and its extension)

**Builders of non-NVIDIA emitters: do not lower any statement below to a hardware operation.**

`vulkane-kernel-text` is the walker every Vulkane text emitter (`vulkane-glsl-emit`, `vulkane-wgsl-emit`) shares: it refuses them by name before it lowers anything else, so no dialect built on it lowers them to a hardware operation. **A dialect author must not add a lowering for any of them.**

The fourteen statements refused by name (the same list as `vulkane-kernel-text`'s `src/decline.rs`, which has the basis):

- Board 434 C (CireSnave 2026-11-13, "434: C."): `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple`.
- Board 434 C extended (CireSnave 2026-11-16): `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (unpopped 0.58).
- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Only a CUDA target lowers it. The text carries `declined by name, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, for a different reason: only a CUDA target spells it.

The refusal is a typed `UnsupportedKernel` whose text carries `declined by name, board 434 C` (the five) or `declined by name, board 434 C extended` (the eight) (`LaunchGrid`: board 539, above), at the top level and inside `If`, `For` and `While` at any depth. This note is pinned by `tests/readme_note.rs`.

## Subgroup collectives (board 506 A)

Board 506 A (narrowed; CireSnave 2026-11-26). Lifted: subgroup-scope `Reduce` (Sum, Prod, Max, Min, And, Or, Xor), `Shuffle`, `Vote` and `Broadcast`. Still declined by name with the 434 C marker: `Scan`, `ReduceWith`, `ScanWith`, `CollectiveTuple`, every block-scope collective, and every collective on GLSL and SPIR-V. The walker's by-name decline takes a `lift_subgroup` flag (`declined_by_name_with`); a dialect that says `subgroup_collectives()` gets the ruled kinds as `Dialect::subgroup_collective` calls and keeps every other kind declined. A collective acts on the *active* invocations; the uniformity guard is Unpopped's `check_kernel`, which refuses a collective under divergent control or after a divergent return, so only uniform placements reach a dialect.

Licensed under MIT OR Apache-2.0.
