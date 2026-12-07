kind: Unpopped's launch corpus run on a device through HLSL
---
Test only. `vulkane-hlsl-emit` runs `unpopped::launch_cases` through `dxc` and a device: the 8 integer cases match the launch interpreter bit for bit (AMD Radeon 610M and NVIDIA RTX 4070 Laptop), and the 3 `F32` cases are pinned as declines. A mutant that binds every view base as 0 fails at `view_pitched_i32`. SPIR-V, GLSL, WGSL and MSL lower none of the corpus yet.
