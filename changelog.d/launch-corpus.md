kind: SPIR-V, GLSL, WGSL and MSL lower Unpopped's launch corpus; it runs on a device through SPIR-V, GLSL, HLSL and WGSL
---
`vulkane-spirv-emit`: a kernel with an `I32`/`U32` scalar parameter that sizes no shared array is now lowered (it was a typed decline). Its ranked buffers are read through strides and a base offset from a uniform params block, laid out as `vulkane-hlsl-emit` states it; buffers take dense bindings and the block follows them; the layout is in `GeneratedKernel::interface`. No bounds check is emitted and the device needs `shaderInt64`. Kernels lowered before are unchanged.

`unpopped::launch_cases` runs on a device against the launch interpreter (AMD Radeon 610M and NVIDIA RTX 4070 Laptop): through SPIR-V, 10 cases match (bit for bit where the corpus says 0 ULPs) and `div_f32` is a pinned decline (Vulkan bounds `OpFDiv` at 2.5 ULP); through `vulkane-hlsl-emit` and `dxc`, the 8 integer cases match and the 3 `F32` cases are pinned declines.

`vulkane-glsl-emit`: the same viewed 32-bit kernels are now lowered, with the same params block; on both devices 10 cases match and `div_f32` is declined.

`vulkane-kernel-text`: new `Dialect::view_offset` and `Dialect::scalar_param` (default: not lowered) and `view_interface`. Fixed: in a float or 8/16-bit integer kernel, a temporary holding a repeated subexpression was typed with the backend's name, so the shader did not compile.

`vulkane-wgsl-emit`: the viewed `I32`/`U32` kernels are now lowered. WGSL has no `i64`, so each stride and base is a `vec2<u32>` in the same place and only its low word is read (exact for every in-range element). Through `naga`, the 8 integer cases match on both devices; the 3 `F32` cases stay declined.

`vulkane-msl-emit`: the viewed `I32`/`U32`/`F32` kernels are now lowered, with the params block at `[[buffer(n)]]` after the `n` buffers; 10 cases lower and `div_f32` is declined. The Metal CI job compiles them; they have not been run on a Metal device.

`vulkane`: new device test of `vkCmdBindDescriptorSets2` and `vkCmdPushConstants2` (Vulkan 1.4), and a coverage table in `docs/vulkan-1.4-coverage.md`. No API change.
