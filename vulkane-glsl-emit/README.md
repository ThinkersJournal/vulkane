# vulkane-glsl-emit

The GLSL compute-shader emitter for [Unpopped](https://crates.io/crates/unpopped). `Glsl::lower_kernel` lowers an
integer kernel-layer kernel to GLSL 4.50 through `vulkane-kernel-text`: `std430` storage buffers, `shared` arrays,
`barrier()` with the memory barriers, `Fence`, and structured control flow. Anything it cannot spell is a typed
`UnsupportedKernel` naming it; the NVIDIA-only statements of board 434 C are refused by name.

## Declined by name (board 434 C and its extension)

**Builders of non-NVIDIA emitters: do not lower any statement below to a hardware operation.**

`vulkane-glsl-emit` targets non-NVIDIA hardware and does **not** lower any of them: `Glsl::lower_kernel` refuses them by name through `vulkane-kernel-text` before it lowers anything else.

The fourteen statements refused by name (the same list as `vulkane-kernel-text`'s `src/decline.rs`, which has the basis):

- Board 434 C (CireSnave 2026-11-13, "434: C."): `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple`.
- Board 434 C extended (CireSnave 2026-11-16): `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (unpopped 0.58).
- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Only a CUDA target lowers it. The text carries `declined by name, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, for a different reason: only a CUDA target spells it.

The refusal is a typed `UnsupportedKernel` whose text carries `declined by name, board 434 C` (the five) or `declined by name, board 434 C extended` (the eight) (`LaunchGrid`: board 539, above), at the top level and inside `If`, `For` and `While` at any depth. This note is pinned by `tests/readme_note.rs`.

Licensed under MIT OR Apache-2.0.
