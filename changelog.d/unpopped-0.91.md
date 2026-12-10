kind: **BREAKING**: take unpopped ~0.91.1 and fishstringer ~0.24.0
---
Every crate that names `unpopped`, `unpopped-vocab`, `unpopped-convert` or `unpopped-cpu-c` now requires `~0.91.1`, and
the Slang crates re-export `fishstringer-slang-emit`, `fishstringer-slang-parse` and `fishstringer-kernels-source`
`~0.24.0`. A consumer that names unpopped types through this workspace's backends must be on unpopped 0.91 too.

`Stmt` gains nine variants upstream: `LetGroup`, `AssignGroup`, `StoreAggregate`, `Trap`, `Print`, `Sleep`, `Sample`,
`MatVec` and `OuterAccumulate`. No emitter here lowers them yet; `vulkane-kernel-text::coverage` says so for each.
