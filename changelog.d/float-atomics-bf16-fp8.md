kind: **BREAKING**: `vulkane-spirv-emit` and `vulkane-glsl-emit` lower F32/F64 atomics, `Bf16` kernels and FP8 storage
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

An `F32` kernel may now hold `Fp8E4M3FN` and `Fp8E5M2` buffers and locals and `Cast` each to and from `F32`, in
`SpirV::lower_kernel` and in `vulkane-glsl-emit`. The conversions are integer operations on the bit patterns; from
`F32` is `NearestEven` with `Wrap` or `ClampFinite`, other rounding modes and one FP8 format to the other are declined.
The host enables `shaderInt8` and `storageBuffer8BitAccess`. FP8 is not a compute dtype, and every operator or
condition over an FP8 value is declined. `vulkane_kernel_text::Dialect` gains `fp8` and `fp8_convert`, both off by
default.

`SpirV::lower_kernel` also declines a float operator whose operands are not of the compute dtype (`F16` or `F64` values
added or negated in an `F32` kernel): such a kernel was lowered to a module that does not validate.

Device-tested on two GPUs against `unpopped`'s oracle, bit for bit: every code to `F32`, and `F32` to each format over
every value, rounding midpoint and special.
