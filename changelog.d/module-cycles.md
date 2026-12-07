kind: two internal module cycles removed
---
No behaviour or public API change. `bf16_exact` moved next to the half-precision literal check in `vulkane-spirv-emit`, and `is_fp8` into the `dialect` module of `vulkane-kernel-text`; `coderipper check MOD-002 --profile extended` reads 0 cycles in both crates (ROADMAP 9d).
