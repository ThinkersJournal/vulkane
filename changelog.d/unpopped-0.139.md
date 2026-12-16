kind: **BREAKING**: unpopped 0.139 and fishstringer 0.31
---
The emitters and `vulkane-kernel-text` build against `unpopped` 0.139.0 and `fishstringer-slang-*` 0.31.0 (were 0.119.1 and 0.29.0).

Thirteen new `Stmt` variants are each classified: `LoadLanes` and `StoreLanes` are rewritten to scalar accesses by `resolve_aggregates` before the walk; `PtrCompare` joins the pointer-local row; `TileAxpby` and `TileShape` join the tile row; `LaneShuffle` and `AtomicCasWeak` are not lowered; `ClusterProxyFence`, `MbarInval` and `Tcgen05Fence`, `Tcgen05St`, `Tcgen05WaitLd`, `Tcgen05WaitSt` are NVIDIA-specific and refused. No refusal of an existing statement changes.

Verified: `cargo check --workspace --all-targets`; the host-side coverage and decline tests of kernel-text and every emitter. Device tests run on CI.

Two behaviours changed with the new `unpopped`: its checker now admits an `F32`/`F64` atomic `Min`/`Max`, which the SPIR-V emitter would have spelled as an integer atomic on the float's bits; both the SPIR-V emitter and the shared text walker now refuse it by name (ROADMAP row 8d). Its launch corpus gains a struct-parameter case (`params_block_i32`), which no emitter here lowers yet; each emitter's corpus test lists it as a named decline. README and doc citations of `vulkane` move from 0.47 to 0.49.
