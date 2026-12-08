kind: typed wrappers pass initialised output structures; push-descriptor set layouts
---
- Fixed: the generated typed wrappers (`*SafeExt`) passed output structures to the driver with `sType` zero, and enumerated
  arrays of such structures uninitialised. The driver reads `sType` and `pNext` of a structure it fills. Each now starts
  with its own `sType` and a null `pNext`.
- Added: `DescriptorSetLayout::new_push_descriptor`, and `DeviceMemory::map_range` (`vkMapMemory2`).
- Tests: `vkCmdPushDescriptorSet2` and a `maintenance5` device, run on AMD Radeon 610M and NVIDIA RTX 4070 Laptop; with the
  fix removed the `maintenance5` test fails on the returned `sType`.
- Added (`vulkane-spirv-emit`): a 32-bit integer kernel may hold `I64`/`U64` locals as element indices (wrapping add,
  subtract and multiply; other 64-bit operators still decline). `Int64` is declared for any module with a 64-bit type,
  including one reached only through a `Cast`. A paged gather is tested on a device (indices below 2^32).
- Added (`vulkane-glsl-emit`, `vulkane-kernel-text`): the same 64-bit index locals through GLSL, with the paged gather
  on a device. `vulkane_kernel_text::Dialect` gains `index64_lit` (default `None`, so other dialects still decline).
- Added (`vulkane-hlsl-emit`, `vulkane-msl-emit`): the same 64-bit index locals. HLSL is tested on a device; the MSL
  text is compiled by the Metal CI job and not run. WGSL still declines them.
