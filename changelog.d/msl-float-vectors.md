kind: MSL keeps F32 packed values as native vectors
---
ROADMAP 8e. An `F32` kernel that `native_vector_kernel` accepts is written with `float2`/`float4` by `vulkane-msl-emit`, under the same `math_mode(safe)` and `contract(off)` pragmas as its scalar float kernels. `half` and `bfloat` kernels are still scalarized.
