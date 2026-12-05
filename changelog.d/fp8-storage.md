kind: `vulkane-spirv-emit` and `vulkane-glsl-emit` lower FP8 storage
---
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
