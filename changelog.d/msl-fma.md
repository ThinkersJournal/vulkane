kind: ADDED: MSL lowers Fma in F32 and F16 kernels
---
ROADMAP 8e. `vulkane-msl-emit` lowers a kernel's `Fma`, scalar and vector, in `F32` and `F16` kernels as Metal `fma`,
which the Metal Shading Language Specification 4.1 states is correctly rounded. A `Bf16` `Fma` stays declined by name.
Also, with no change in output or public API: an internal type of `vulkane-spirv-emit` is split by concern (ROADMAP 9b).
