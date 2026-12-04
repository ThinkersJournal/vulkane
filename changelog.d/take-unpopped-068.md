kind: **BREAKING**: take unpopped ~0.68 and fishstringer ~0.18
---
`unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` requirements move from `~0.67.0` to
`~0.68.0`; `fishstringer-slang-emit`, `fishstringer-slang-parse` and `fishstringer-kernels-source` from
`~0.17.0` to `~0.18.0`. Breaking because these crates' types appear in vulkane crates' public APIs, so a
consumer must move with them. No vulkane source change was needed.
The minimum Rust version of `vulkane-hlsl-parse` and `vulkane-slang-parse` rises from 1.90 to 1.91:
`unpopped-convert` 0.68.2 does not compile on 1.90.
