kind: SPIR-V, GLSL, WGSL and MSL lower `Popc`, `Clz` and `Brev` (ROADMAP 8v)
---
`vulkane-spirv-emit`, `vulkane-glsl-emit`, `vulkane-wgsl-emit` and `vulkane-msl-emit` lower `UnaryOp::Popc`, `Clz` and `Brev` at `I32` and
`U32`, with the IR's meaning: `Clz` of zero is 32 and of a negative value is 0. Each is run on a device over zero, all
ones, the signed extremes and every single bit. They are lowered only where the operand is a 32-bit scalar: an 8-, 16-
or 64-bit operand is still declined, as is any vector, and `vulkane-hlsl-emit` still declines all
three. `vulkane-kernel-text`'s `Dialect` gains `int_bits`, whose default declines.

Tests only: the MSL paged gather and byte-addressed places now run on the hosted Metal device, not just compile.
