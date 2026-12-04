# vulkane-hlsl-emit

The HLSL compute-shader emitter for [Unpopped](https://crates.io/crates/unpopped): `Hlsl` lowers a scalar
elementwise `KernelPlan` to HLSL source that `dxc -T cs_6_2 -spirv` compiles. It is a thin layer over
`fishstringer-slang-emit` (the Slang text for this path is already HLSL); it changes the entry prefix, the
header and the compiler-argument line (`required_dxc_args`: `-denorm preserve` for f32). Scope and declined
set are the Slang emitter's.

Bindings carry no `register(..)`: with `-spirv`, `t0`/`t1`/`u0` collide on SPIR-V binding 0. Declaration
order gives bindings 0..N.

Not yet on crates.io (first publish is the PM's).

## Declined: `LaunchGrid` and `max_depth`

- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Emitters for targets other than NVIDIA CUDA risk infringing US 12,650,881 or US 12,801,436 by implementing it (`unpopped` `docs/PATENT-SWEEP.md`; findings, not a clearance, not legal advice); do not lower it. The text carries `declined: possible exposure, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, not for a patent: only a CUDA target spells it.

Licensed under either of Apache-2.0 or MIT, at your option. Provenance: `THIRD-PARTY-NOTICES.md`.

## Subgroup collectives (board 506 "A", narrowed)

`Backend::lower_kernel` lowers **integer** (`I32`/`U32`) subgroup-scope `Reduce` (Sum, Prod, Max, Min, And, Or, Xor), `Shuffle` and `Broadcast` to HLSL wave intrinsics, through `fishstringer-slang-emit`'s plain HLSL entry. The launch must state one subgroup size (a power of two in 4..=128); compile with `dxc -T cs_6_6` or later, to DXIL. The text starts with two `#error` guards, so `dxc -spirv` and `slangc` refuse it: SPIR-V group operations stay declined. A text guard is a default, not enforcement. Everything else about collectives stays declined: `Vote` (vote hold), scans, `ReduceWith`, `ScanWith`, `CollectiveTuple`, block scope, and float or 16-bit kernels. NOT validated on any device. The lift is CireSnave's risk call (2026-11-26) on basis of `unpopped` `docs/PATENT-SWEEP.md`, US8539204B2 claims 1, 12, 13: "outside as read" is a reading of public documents, not a clearance; no attorney; findings, not advice.

## Declined: possible patent exposure (board 434 C and its extension)

CireSnave 2026-11-16, verbatim: *"For that patent, we add a note about the potential for infringement if non-Nvidia-specific emitters lower those operations to hardware ops and we ensure our projects' emitters for other manufacturers' hardware know about that and we consider ourselves not infringing."* The patent is NVIDIA US11803380B2 (a synchronization barrier with an arrival counter, a phase and a hardware copy operator).

This emitter targets non-NVIDIA hardware and does **not** lower `Stmt::MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk` on an mbarrier, `Tcgen05Commit` (it arrives on an mbarrier), or `WgmmaWait` to hardware operations; it refuses them by name with a typed error. `WgmmaWait` is a separate patent (NVIDIA US12204897B2 and its continuation US12710961B2: a wait on a count of pending matrix-multiply operations); same rule, CireSnave 2026-11-16 (second ruling), verbatim: *"I think we treat that patent like the others that are Nvidia-only. Add a note and specifically notify our non-Nvidia-emitter builders about the potential for infringement and not to."* **Builders of non-NVIDIA emitters: lowering any of these to a hardware operation risks infringement; do not.** Board 434 C (CireSnave 2026-11-13, his answer was "434: C."; the option it chose, paraphrased from the board record): emitters may lower `AsyncWait`, `CopyAsync`, `AsyncCommit` and `Collective` for NVIDIA devices and **decline by name for non-NVIDIA devices**, which this emitter is; the async three are NVIDIA US11294713B2 and US12118382B2 (an API that blocks a thread's instructions around an asynchronous shared-memory copy). `CollectiveTuple`, the tuple form of `Collective`, is named with the same marker (pm-kernels 2026-11-17: rockfish, bonefish and fishstringer decline the whole collective family). Thirteen names under board 434 C and its extension: those five, the seven above and `CopyUnpack` (unpopped 0.58; its own doc applies the `CopyBulk` patent note), all declined with the board 434 C extended text. `LaunchGrid` (board 539, its own text) makes fourteen. Status: `Backend::lower_kernel` refuses each of the fourteen by name (except the `Collective` kinds listed above) with `LowerError::UnsupportedKernel` (the text carries `declined: possible exposure, board 434 C` for the four of board 434 C and `... board 434 C extended` for the seven of the extension), at the top level and inside `If`, `For` and `While` at any depth, and, for every other kernel, refuses float kernels by name (HLSL has no spelling for SignedZeroInfNanPreserve: `float_kernel_refusal` in `src/lib.rs`) and passes the rest to `fishstringer-slang-emit`'s `lower_kernel`. What that Slang path lowers is its own scope and is UNVERIFIED here: this README makes no claim about it beyond the refusals above. `tests/patent_decline.rs` pins all fourteen names at six nesting shapes and has a control that an innocent kernel does not carry the marker. The walk (`src/patent_decline.rs`) matches every `Stmt` variant explicitly with no wildcard arm, so a new statement in `unpopped` fails to compile until it is classified.
