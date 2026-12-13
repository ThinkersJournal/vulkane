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

- Board 539 (CireSnave 2026-12-02): `LaunchGrid` (a running kernel starts a new grid). Only a CUDA target lowers it. The text carries `declined by name, board 539`. `KernelFn::max_depth` (bounded recursion) is also refused by name, for a different reason: only a CUDA target spells it.

Licensed under either of Apache-2.0 or MIT, at your option. Provenance: `THIRD-PARTY-NOTICES.md`.

## Subgroup collectives (board 506 "A", narrowed)

`Backend::lower_kernel` lowers **integer** (`I32`/`U32`) subgroup-scope `Reduce` (Sum, Prod, Max, Min, And, Or, Xor), `Shuffle` and `Broadcast` to HLSL wave intrinsics, through `fishstringer-slang-emit`'s plain HLSL entry. The launch must state one subgroup size (a power of two in 4..=128); compile with `dxc -T cs_6_6` or later, to DXIL. The text starts with two `#error` guards, so `dxc -spirv` and `slangc` refuse it: SPIR-V group operations stay declined. A text guard is a default, not enforcement. Everything else about collectives stays declined: `Vote` (vote hold), scans, `ReduceWith`, `ScanWith`, `CollectiveTuple`, block scope, and float or 16-bit kernels. NOT validated on any device. Ruled 2026-11-26.

## Declined by name (board 434 C and its extension)

This emitter targets non-NVIDIA hardware and does **not** lower these statements to hardware operations; it refuses them by name with a typed error: `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple` (board 434 C: decline by name for non-NVIDIA devices), and `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (board 434 C extended). `LaunchGrid` (board 539, its own text) makes fourteen. Status: `Backend::lower_kernel` refuses each of the fourteen by name (except the `Collective` kinds listed above) with `LowerError::UnsupportedKernel` (the text carries `declined by name, board 434 C` for the four of board 434 C and `... board 434 C extended` for the seven of the extension), at the top level and inside `If`, `For` and `While` at any depth, and, for every other kernel, refuses float kernels by name (HLSL has no spelling for SignedZeroInfNanPreserve: `float_kernel_refusal` in `src/lib.rs`) and passes the rest to `fishstringer-slang-emit`'s `lower_kernel`. What that Slang path lowers is its own scope and is UNVERIFIED here: this README makes no claim about it beyond the refusals above. `tests/patent_decline.rs` pins all fourteen names at six nesting shapes and has a control that an innocent kernel does not carry the marker. The walk (`src/patent_decline.rs`) matches every `Stmt` variant explicitly with no wildcard arm, so a new statement in `unpopped` fails to compile until it is classified.
