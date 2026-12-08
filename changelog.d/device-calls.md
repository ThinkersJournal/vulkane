kind: device calls in GLSL and SPIR-V (`lower_module`)
---
ROADMAP 8g, first slice. `vulkane_kernel_text::lower_module(dialect, module, entry)` and
`vulkane_glsl_emit::lower_module(module, entry)` write each function the entry reaches as a shader function, callees first,
mirroring `unpopped-cpu-c`'s `lower_module`. `Dialect` gains a defaulted `function` method; a dialect without it declines.
v1 is `I32`/`U32` without views: a callee takes scalars and flat buffers of the compute dtype, has no allocation and returns
at most one value. A shader function cannot take a storage buffer, so a callee is written once for each set of buffers it is
called with. Array and struct
arguments, `CallTuple`, `ExternCall`, floats and the other targets are typed declines or still `UnsupportedKernel`.
`vulkane_spirv_emit::lower_module` lowers the same set as `OpFunction`/`OpFunctionCall`; `vulkane_kernel_text` also exports the
shared callee limits and instance naming (`reached`, `callee_refusal`, `bind_of`, `bound`, `name_of`, `Bind`).
Verified (GLSL and SPIR-V): a two-deep call with an early `Return` in a callee, and buffers bound through two calls in swapped order,
`spirv-val` clean and exact on NVIDIA and AMD.
