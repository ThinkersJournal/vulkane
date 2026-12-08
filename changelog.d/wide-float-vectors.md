kind: F16 and F64 packed values stay native vectors in SPIR-V and GLSL
---
ROADMAP 8e. `vulkane-spirv-emit` and `vulkane-glsl-emit` keep `F16` and `F64` packed values of 2 or 4 lanes as native vectors
instead of scalarizing the kernel.
