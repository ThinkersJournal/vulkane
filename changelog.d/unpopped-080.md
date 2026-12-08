kind: **BREAKING**: take unpopped ~0.80.0 and fishstringer ~0.23.0
---
**BREAKING**: `unpopped` / `unpopped-vocab` / `unpopped-convert` move to `~0.80.0` and `fishstringer-*` to
`~0.23.0`; their types are in this project's public API.

- `Stmt::WgmmaFence` is declined by name as NVIDIA-specific, with `Wgmma` and `WgmmaCommit`.
- Packed values: a whole-vector load or store is now refused by name.
