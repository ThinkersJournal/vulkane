kind: device calls in GLSL, SPIR-V, WGSL, MSL and HLSL (`lower_module`)
---
ROADMAP 8g, first slice. `vulkane_kernel_text::lower_module(dialect, module, entry)` and
`vulkane_glsl_emit::lower_module(module, entry)` write each function the entry reaches as a shader function, callees first,
mirroring `unpopped-cpu-c`'s `lower_module`. `Dialect` gains a defaulted `function` method; a dialect without it declines.
v1 is `I32`/`U32` without views: a callee takes scalars and flat buffers of the compute dtype, has no allocation. A callee
may return several values (`CallTuple`: the first is returned, the rest go to out-parameters; a struct in SPIR-V). A shader function cannot take a storage buffer, so a callee is written once for each set of buffers it is
called with. An array argument
(`CallArg::Alloc`, a shared or private array of the entry) is written the same way, one instance per array; MSL, which
declares arrays in the kernel, passes them as pointers (`Dialect` gains a defaulted `array_argument`). A struct
argument (written out or a local group) is passed as its fields. `ExternCall`, floats and the other targets are typed declines or still `UnsupportedKernel`.
`vulkane_spirv_emit::lower_module` lowers the same set as `OpFunction`/`OpFunctionCall`; `vulkane_kernel_text` also exports the
shared callee limits and instance naming (`reached`, `callee_refusal`, `bind_of`, `bound`, `name_of`, `Bind`, `Target`, `instance`).
`vulkane_wgsl_emit::lower_module` lowers the same set, passing the entry's `lid`/`wid` to each function. An atomic in any of the functions
types the buffer `atomic<T>` for the whole module (MSL, which passes buffers as arguments, still declines atomics in a
module). `Dialect` also gains defaulted `entry_marker`, `call_prefix` and `buffer_argument`.
`vulkane_msl_emit::lower_module` lowers the same set, passing each function `tid`/`gid` and the buffers it is called on, and
declining a subgroup id in a callee. The MSL is compiled and run by the Metal CI job only.
Verified (GLSL, SPIR-V and WGSL through naga): a two-deep call with an early `Return` in a callee, and buffers bound through two calls in swapped order,
`spirv-val` clean and exact on NVIDIA and AMD.
`vulkane_hlsl_emit::lower_module` lowers the same set, passing each function `gtid`/`gid`.
Verified (HLSL): the same two modules through `dxc`, `spirv-val` clean and exact on NVIDIA and AMD.
A module whose entry has 64-bit index locals is declined by name.
