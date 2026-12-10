kind: SPIR-V, GLSL and WGSL lower `Popc`, `Clz` and `Brev` (ROADMAP 8v)
---
`vulkane-spirv-emit`, `vulkane-glsl-emit` and `vulkane-wgsl-emit` lower `UnaryOp::Popc`, `Clz` and `Brev` at `I32` and
`U32`, with the IR's meaning: `Clz` of zero is 32 and of a negative value is 0. Each is run on a device over zero, all
ones, the signed extremes and every single bit. They are lowered only where the operand is a 32-bit scalar: an 8-, 16-
or 64-bit operand is still declined, as is any vector, and `vulkane-hlsl-emit` and `vulkane-msl-emit` still decline all
three. `vulkane-kernel-text`'s `Dialect` gains `int_bits`, whose default declines.
