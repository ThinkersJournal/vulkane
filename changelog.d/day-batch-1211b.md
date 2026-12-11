kind: **BREAKING**: unpopped ~0.91.2, fishstringer ~0.24.1 and naga 31; WGSL and MSL type puns (ROADMAP 8h)
---
Every crate that names `unpopped`, `unpopped-vocab`, `unpopped-convert` or `unpopped-cpu-c` now requires `~0.91.2`, and
the Slang crates re-export `fishstringer-slang-emit`, `fishstringer-slang-parse` and `fishstringer-kernels-source`
`~0.24.1`. A consumer that names unpopped types through this workspace's backends must be on unpopped 0.91 too.
`Stmt` gains nine variants upstream: `LetGroup`, `AssignGroup`, `StoreAggregate`, `Trap`, `Print`, `Sleep`, `Sample`,
`MatVec` and `OuterAccumulate`. No emitter here lowers them yet; `vulkane-kernel-text::coverage` says so for each.

`vulkane`'s optional `naga` dependency moves from 30 to 31.0.1. `vulkane::safe::naga::compile_glsl` takes a
`naga::ShaderStage`, so a caller of it must move to naga 31 with this release. A caller without the `naga` feature sees
no change. `vulkane-wgsl-emit` and `vulkane-wgsl-parse` test against naga 31.0.1. It still rejects `enable subgroups;`
and still accepts a barrier under divergent control, so the decline and the walker's own guard stay.

`vulkane-wgsl-emit` lowers `Place::Raw` and `Place::AllocRaw`, which it declined before, and a pun between `I32` and
`U32` through them (`bitcast`). `vulkane-msl-emit` lowers a pun between `I32`, `U32` and `F32` (`as_type`). A pun
between sizes is still declined. The WGSL kernels are compiled by naga and run on a device; the MSL ones run on the
hosted Metal device, which is not Apple hardware. A byte-addressed load or store of a buffer that an atomic also touches
is now spelled as an atomic access in WGSL and MSL, as an element access of that buffer already was.

Tests and ROADMAP only (8d): `unpopped`'s checker rejects `AtomicOp::Min` and `Max` on `F32` and `F64`, so no emitter
has a lowering to write; a test in `vulkane-spirv-emit` fails if that changes, with `Add` on the same kernel as its
control.
