kind: F32 packed Min and Max stay native vectors
---
ROADMAP 8e. A float `Min`/`Max` on packed values no longer scalarizes the kernel: `vulkane-spirv-emit`, `vulkane-glsl-emit` and `vulkane-msl-emit` spell the NaN-propagating, first-operand-on-ties pick lane-wise on the vector.
