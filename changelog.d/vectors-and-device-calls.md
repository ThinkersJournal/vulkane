kind: packed values stay native vectors; atomics in MSL device-call modules; ExternCall declined by name
---
ROADMAP 8e. An `I32`/`U32` kernel whose packed values are used only through `Pack`, `Add`, `Sub`, `Mul`, `Min`, `Max` and `Extract` is written with `ivec2`/`ivec4` or `uvec2`/`uvec4` by `vulkane-glsl-emit`, with `OpTypeVector` by `vulkane-spirv-emit`, with `vec2<i32>`-family types by `vulkane-wgsl-emit` and with `int2`-family types by `vulkane-msl-emit` (compiled and run only by the Metal CI job), through the vector seam of `unpopped` 0.80. Every other packed kernel is scalarized as before. `vulkane-kernel-text`'s `Dialect` gains two defaulted methods, `native_vectors` and `vector`, and the crate exports `native_vector_kernel`. All four also lower scalar `Min` and `Max` in 32-bit integer kernels, which were declined before. Device-tested bit-exact per lane on NVIDIA and AMD.

ROADMAP 8e. An `F32` kernel whose packed values are used only through `Pack`, `Add`, `Sub`, `Mul` and `Extract` is written with `OpTypeVector` by `vulkane-spirv-emit` (every multiply, add and subtract `NoContraction`) and with `precise vec2`/`vec4` by `vulkane-glsl-emit`. Three lanes still scalarize the kernel. `native_vector_kernel` now accepts such `F32` kernels.

ROADMAP 8e. An `F32` kernel that `native_vector_kernel` accepts is written with `float2`/`float4` by `vulkane-msl-emit`, under the same `math_mode(safe)` and `contract(off)` pragmas as its scalar float kernels. `half` and `bfloat` kernels are still scalarized.

ROADMAP 8e. A float `Min`/`Max` on packed values no longer scalarizes the kernel: `vulkane-spirv-emit`, `vulkane-glsl-emit` and `vulkane-msl-emit` spell the NaN-propagating, first-operand-on-ties pick lane-wise on the vector.

ROADMAP 8e. `vulkane-spirv-emit` and `vulkane-glsl-emit` keep `F16` and `F64` packed values of 2 or 4 lanes as native vectors
instead of scalarizing the kernel.

ROADMAP 8g. `vulkane_msl_emit::lower_module` no longer declines atomics: a buffer or shared array that any function of the
module applies an atomic to is an `atomic_*` pointer in every signature. `vulkane_kernel_text::Dialect` gains defaulted
`atomic_buffer_argument` and `atomic_array_argument`. The MSL is compiled and run by the Metal CI job only.

ROADMAP 8g. The five `lower_module`s refuse a reached `Stmt::ExternCall` naming the declaration and its bodies, through the
new `vulkane_kernel_text::declined_extern`. The `reference` kernel is not substituted: a call of it would not carry the
declared `sync` or `volatile` effects.
