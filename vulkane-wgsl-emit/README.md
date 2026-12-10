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

- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Emitters for targets other than NVIDIA CUDA risk infringing US 12,650,881 or US 12,801,436 by implementing it (`unpopped` `docs/PATENT-SWEEP.md`; findings, not a clearance, not legal advice); do not lower it. The text carries `declined: possible exposure, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, not for a patent: only a CUDA target spells it.

Licensed under either of Apache-2.0 or MIT, at your option.

## Subgroup collectives (board 506 A): emitted, unvalidated

Board 506 A (narrowed; CireSnave 2026-11-26): lifted by CireSnave as his risk call; "outside as read" is a reading of public documents, not a clearance; no attorney; findings, not advice. Lifted: subgroup-scope `Reduce` (Sum, Prod, Max, Min, And, Or, Xor), `Shuffle`, `Vote` and `Broadcast`. Still declined by name with the 434 C marker: `Scan`, `ReduceWith`, `ScanWith`, `CollectiveTuple`, every block-scope collective, and every collective on GLSL and SPIR-V.

**Emitted, not validated, not run on a device.** The WGSL text (`enable subgroups;`, `subgroupAdd` and the rest, explicit selects where the IR defines an edge WGSL leaves undefined) is pinned by tests against the WebGPU specification; no WGSL compiler in this repository's CI accepts `enable subgroups;` yet (naga 31.0.1 rejects it, which a test pins), so Tint or Dawn validation is a recorded ROADMAP row, not a claim.

## Declined: possible patent exposure (board 434 C and its extension)

CireSnave 2026-11-16, verbatim: *"For that patent, we add a note about the potential for infringement if non-Nvidia-specific emitters lower those operations to hardware ops and we ensure our projects' emitters for other manufacturers' hardware know about that and we consider ourselves not infringing."* The patent is NVIDIA US11803380B2 (a synchronization barrier with an arrival counter, a phase and a hardware copy operator).

This emitter targets non-NVIDIA hardware and does **not** lower `Stmt::MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk` on an mbarrier, `Tcgen05Commit` (it arrives on an mbarrier), or `WgmmaWait` to hardware operations; it refuses them by name with a typed error. `WgmmaWait` is a separate patent (NVIDIA US12204897B2 and its continuation US12710961B2: a wait on a count of pending matrix-multiply operations); same rule, CireSnave 2026-11-16 (second ruling), verbatim: *"I think we treat that patent like the others that are Nvidia-only. Add a note and specifically notify our non-Nvidia-emitter builders about the potential for infringement and not to."* **Builders of non-NVIDIA emitters: lowering any of these to a hardware operation risks infringement; do not.** Board 434 C (CireSnave 2026-11-13, his answer was "434: C."; the option it chose, paraphrased from the board record): emitters may lower `AsyncWait`, `CopyAsync`, `AsyncCommit` and `Collective` for NVIDIA devices and **decline by name for non-NVIDIA devices**, which this emitter is; the async three are NVIDIA US11294713B2 and US12118382B2 (an API that blocks a thread's instructions around an asynchronous shared-memory copy). `CollectiveTuple`, the tuple form of `Collective`, is named with the same marker (pm-kernels 2026-11-17: rockfish, bonefish and fishstringer decline the whole collective family). Thirteen names under board 434 C and its extension: those five, the seven above and `CopyUnpack` (unpopped 0.58; its own doc applies the `CopyBulk` patent note), all declined with the board 434 C extended text. `LaunchGrid` (board 539, its own text) makes fourteen. Status: `Backend::lower_kernel` refuses each of the fourteen by name with `LowerError::UnsupportedKernel` (the text carries `declined: possible exposure, board 434 C` for the four of board 434 C and `... board 434 C extended` for the seven of the extension), at the top level and inside `If`, `For` and `While` at any depth, and lowers every other kernel-layer kernel through `vulkane-kernel-text` (`WgslKernel` dialect): integer kernels, where a statement or type WGSL cannot spell is a typed `UnsupportedKernel` naming it (measured by `tests/kernel_lowering.rs`; float kernels are not claimed here). `tests/patent_decline.rs` pins all fourteen names at six nesting shapes and has a control that an innocent kernel does not carry the marker. The walk (`src/patent_decline.rs`) matches every `Stmt` variant explicitly with no wildcard arm, so a new statement in `unpopped` fails to compile until it is classified.
