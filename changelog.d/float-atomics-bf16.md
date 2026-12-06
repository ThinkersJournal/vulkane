kind: **BREAKING**: `vulkane-spirv-emit` and `vulkane-glsl-emit` lower F32/F64 atomics and `Bf16` kernels
---
**BREAKING**: `vulkane_spirv_emit::RequiredFeatures` gains the fields `atomic_float32_add` and
`atomic_float64_add`.

`SpirV::lower_kernel` lowers `AtomicRmw` `Add` (`OpAtomicFAddEXT`) and `Exchange` in an `F32` or `F64` kernel;
they were a typed decline. The host enables `VK_EXT_shader_atomic_float` and the matching feature. `F16` atomics
stay declined. Contended updates of a buffer and of a workgroup array are exact on a device.

`vulkane-glsl-emit` lowers the same two operations in an `F32` or `F64` kernel and declares
`GL_EXT_shader_atomic_float`; contended updates of a buffer and of a workgroup array are exact on a device.

`SpirV::lower_kernel` lowers a `Bf16` kernel: buffer elements are their 16 bits, arithmetic is `f32`, and each result is
rounded back to bfloat16 (ties to even) with integer instructions, so `VK_KHR_shader_bfloat16` is not needed. The host
enables `shaderInt16` and `storageBuffer16BitAccess`; the device must also report the 32-bit float controls that
`required_features` names, `DenormPreserve` among them. Casts to or from `Bf16`, atomics and inexact literals are
declined.

`vulkane-glsl-emit` lowers the same kernels the same way (`uint16_t` buffers and a rounding function in the shader).
`vulkane_kernel_text::Dialect` gains `buffer_read` and `buffer_write`, both defaulted to the identity.

Both are device-tested on one GPU against a host oracle; a second GPU that does not report `DenormPreserve` for 32-bit
floats skips by name. `Bf16` plans stay unsupported.
