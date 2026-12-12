kind: **BREAKING**: `unpopped` 0.112 and `fishstringer` 0.26
---
The `unpopped` crates move from 0.91.2 to 0.112 and the `fishstringer` crates from 0.24.1 to 0.26. Their types are part of the public API of these crates, so a consumer must move with them.

`unpopped` adds 38 statements. None is lowered: the SPIR-V, GLSL, HLSL, WGSL and MSL emitters refuse a kernel that holds one, with `LowerError::UnsupportedKernel`. In `vulkane-kernel-text`, `coverage` reports `BindlessLoad` and `BindlessStore` as waiting on ROADMAP row 9i and the other 36 as NVIDIA-specific, each with its reason.
