kind: **BREAKING**: take unpopped ~0.75.5 and fishstringer ~0.21
---
**BREAKING**: `unpopped` / `unpopped-vocab` / `unpopped-convert` move to `~0.75.5` and `fishstringer-*` to
`~0.21.0`; their types are in this project's public API.

The kernel emitters decline the new `Stmt::SetPtr` (pointer locals are not lowered). `ScalarExpr::ConstInt` now
carries an `i128`; a value outside the `i64` range is a typed decline, never truncated.
