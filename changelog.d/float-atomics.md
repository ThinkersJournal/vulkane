kind: **BREAKING**: `vulkane-spirv-emit` and `vulkane-glsl-emit` lower F32/F64 atomic add and exchange
---
**BREAKING**: `vulkane_spirv_emit::RequiredFeatures` gains the fields `atomic_float32_add` and
`atomic_float64_add`.

`SpirV::lower_kernel` lowers `AtomicRmw` `Add` (`OpAtomicFAddEXT`) and `Exchange` in an `F32` or `F64` kernel;
they were a typed decline. The host enables `VK_EXT_shader_atomic_float` and the matching feature. `F16` atomics
stay declined. Contended updates of a buffer and of a workgroup array are exact on a device.

`vulkane-glsl-emit` lowers the same two operations in an `F32` or `F64` kernel and declares
`GL_EXT_shader_atomic_float`; contended updates of a buffer and of a workgroup array are exact on a device.
