kind: `vulkane-spirv-emit` and `vulkane-glsl-emit` lower `Bf16` kernels
---
`SpirV::lower_kernel` lowers a `Bf16` kernel: buffer elements are their 16 bits, arithmetic is `f32`, and each result is
rounded back to bfloat16 (ties to even) with integer instructions, so `VK_KHR_shader_bfloat16` is not needed. The host
enables `shaderInt16` and `storageBuffer16BitAccess`; the device must also report the 32-bit float controls that
`required_features` names, `DenormPreserve` among them. Casts to or from `Bf16`, atomics and inexact literals are
declined.

`vulkane-glsl-emit` lowers the same kernels the same way (`uint16_t` buffers and a rounding function in the shader).
`vulkane_kernel_text::Dialect` gains `buffer_read` and `buffer_write`, both defaulted to the identity.

Both are device-tested on one GPU against a host oracle; a second GPU that does not report `DenormPreserve` for 32-bit
floats skips by name. `Bf16` plans stay unsupported.
