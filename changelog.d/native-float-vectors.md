kind: SPIR-V and GLSL keep F32 packed values as native vectors
---
ROADMAP 8e. An `F32` kernel whose packed values are used only through `Pack`, `Add`, `Sub`, `Mul` and `Extract` is written with `OpTypeVector` by `vulkane-spirv-emit` (every multiply, add and subtract `NoContraction`) and with `precise vec2`/`vec4` by `vulkane-glsl-emit`. A float `Min` or `Max` on a packed value, or three lanes, still scalarizes the kernel. `native_vector_kernel` now accepts such `F32` kernels. MSL float kernels are unchanged.
