kind: `vulkane-glsl-emit` lowers 64-bit integer atomics
---
`Glsl::lower_kernel` now lowers `AtomicRmw` and `AtomicCas` in an `I64`/`U64` kernel through
`GL_EXT_shader_atomic_int64` (declared only when such a kernel has an atomic); they were a typed decline.
The device must have `shaderBufferInt64Atomics` (buffers) or `shaderSharedInt64Atomics` (workgroup
arrays): the host's check. Relaxed order only, as at 32 bits. Verified through `glslangValidator` and
`spirv-val`, with 1024 contended updates of a buffer exact on a device; workgroup arrays are not
device-tested.
