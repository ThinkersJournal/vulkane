kind: **BREAKING**: unpopped 0.152.1 and fishstringer 0.34
---
Depend on unpopped `~0.152.1` and fishstringer `~0.34.0`. A layered `Stmt::Sample` (one with a `layer` index) is refused by name in the kernel-text and SPIR-V emitters; rank-1 reads lower as before. Verified with `cargo check --workspace --all-targets`; the device tests run in CI.
