kind: SPIR-V, GLSL, WGSL and MSL lower `Popc`, `Clz` and `Brev` (ROADMAP 8v); WGSL takes 8- and 16-bit integer buffers, HLSL 8-bit ones (8e)
---
`vulkane-spirv-emit`, `vulkane-glsl-emit`, `vulkane-wgsl-emit` and `vulkane-msl-emit` lower `UnaryOp::Popc`, `Clz` and `Brev` at `I32` and
`U32`, with the IR's meaning: `Clz` of zero is 32 and of a negative value is 0. Each is run on a device over zero, all
ones, the signed extremes and every single bit. They are lowered only where the operand is a 32-bit scalar: an 8-, 16-
or 64-bit operand is still declined, as is any vector, and `vulkane-hlsl-emit` still declines all
three. `vulkane-kernel-text`'s `Dialect` gains `int_bits`, whose default declines.

Tests only: the MSL paged gather and byte-addressed places now run on the hosted Metal device, not just compile.

`vulkane-wgsl-emit` lowers `I8`, `U8`, `I16` and `U16` buffers and locals in an `I32`/`U32` kernel, which it declined
before. WGSL has no such types, so the buffer is bound as `u32` words holding the same bytes a native narrow buffer
holds; **its size must be a multiple of 4 bytes**. A store is two atomics on the word, and no 8- or 16-bit device
feature is needed. `vulkane-kernel-text`'s `Dialect` gains `packed_narrow`, `packed_load` and `packed_store`, all
defaulted.

`vulkane-hlsl-emit` lowers `I8` and `U8` buffers and locals in an `I32`/`U32` kernel, which it declined before. `dxc`
has no 8-bit type, so every narrow buffer of such a kernel is bound as `uint` words in the same way (**size a multiple
of 4 bytes**), with no `dxc` flag and no 8- or 16-bit device feature. A kernel with only 16-bit types lowers as before.
