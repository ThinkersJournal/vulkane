# vulkane-wgsl-emit

The WGSL compute-shader emitter for [Unpopped](https://crates.io/crates/unpopped): `Wgsl` lowers a scalar contiguous
elementwise `KernelPlan` to a WGSL module: `@group(0) @binding(K) var<storage, read> input{K}: array<T>;`, one
`var<storage, read_write> output: array<T>;`, and a `@compute @workgroup_size(256, 1, 1)` entry. Operands are bound 0..N in
declaration order (inputs, then the output).

Dtypes: `f32` (and `F32Strict`), `i32`, `u32`. Everything else is a **typed decline**, never an approximation: WGSL has no
`f64`, no 64-bit or 8-bit integers (and no 16-bit integers), and `f16` needs `enable f16;` (not emitted yet). Ops with no exact
WGSL spelling (`erf` family, `copysign`, `nextafter`, a fused `fma`, casts, integer div/rem) decline with the op named.

A kernel (`lower_kernel`) may still hold 8- and 16-bit integer **buffers** in an `i32`/`u32` computation, reached through
wrapping casts: each is bound as `u32` words holding the same bytes, little-endian, so **its size must be a multiple of 4
bytes**.

WGSL has no way to request IEEE subnormal handling, so f32 results near zero are the device's, and its specification (15.7.5) lets an implementation reassociate and fuse operations, so a multiply feeding an add may round once. The emitted header says both.

Not yet on crates.io (first publish is the PM's).

## Declined: `LaunchGrid` and `max_depth`

- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Only a CUDA target lowers it. The text carries `declined by name, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, for a different reason: only a CUDA target spells it.

Licensed under either of Apache-2.0 or MIT, at your option.

## Subgroup collectives (board 506 A): emitted, unvalidated

Board 506 A (narrowed; CireSnave 2026-11-26). Lifted: subgroup-scope `Reduce` (Sum, Prod, Max, Min, And, Or, Xor), `Shuffle`, `Vote` and `Broadcast`. Still declined by name with the 434 C marker: `Scan`, `ReduceWith`, `ScanWith`, `CollectiveTuple`, every block-scope collective, and every collective on GLSL and SPIR-V.

**Emitted, not validated, not run on a device.** The WGSL text (`enable subgroups;`, `subgroupAdd` and the rest, explicit selects where the IR defines an edge WGSL leaves undefined) is pinned by tests against the WebGPU specification; no WGSL compiler in this repository's CI accepts `enable subgroups;` yet (naga 31.0.1 rejects it, which a test pins), so Tint or Dawn validation is a recorded ROADMAP row, not a claim.

## Declined by name (board 434 C and its extension)

This emitter targets non-NVIDIA hardware and does **not** lower these statements to hardware operations; it refuses them by name with a typed error: `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple` (board 434 C: decline by name for non-NVIDIA devices), and `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (board 434 C extended). `LaunchGrid` (board 539, its own text) makes fourteen. Status: `Backend::lower_kernel` refuses each of the fourteen by name with `LowerError::UnsupportedKernel` (the text carries `declined by name, board 434 C` for the four of board 434 C and `... board 434 C extended` for the seven of the extension), at the top level and inside `If`, `For` and `While` at any depth, and lowers every other kernel-layer kernel through `vulkane-kernel-text` (`WgslKernel` dialect): integer kernels, where a statement or type WGSL cannot spell is a typed `UnsupportedKernel` naming it (measured by `tests/kernel_lowering.rs`; float kernels are not claimed here). `tests/patent_decline.rs` pins all fourteen names at six nesting shapes and has a control that an innocent kernel does not carry the marker. The walk (`src/patent_decline.rs`) matches every `Stmt` variant explicitly with no wildcard arm, so a new statement in `unpopped` fails to compile until it is classified.
