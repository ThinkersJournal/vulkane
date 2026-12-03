kind: **BREAKING**: take `unpopped` ~0.67 and FishStringer ~0.17
---
- The emitters, parsers and test support take `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` `~0.67.0` and `fishstringer-slang-emit`, `fishstringer-slang-parse` and `fishstringer-kernels-source` `~0.17.0`.
- `Stmt::LaunchGrid` is refused by name with a typed `UnsupportedKernel` by the GLSL, WGSL, HLSL, MSL and SPIR-V emitters, carrying `declined: possible exposure, board 539` (US 12,650,881, US 12,801,436; findings, not a clearance, not legal advice). `vulkane-kernel-text` gains `DECLINED_539` and reports it as `Coverage::Patent`.
- A kernel with `KernelFn::max_depth` set (bounded recursion) is refused by name by the same emitters (`DECLINED_MAX_DEPTH`).
- Verified by `tests/launch_decline.rs` in each emitter, on `unpopped`'s published `LaunchGrid` fixture.
