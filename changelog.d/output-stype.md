kind: typed wrappers pass initialised output structures; push-descriptor set layouts
---
- Fixed: the generated typed wrappers (`*SafeExt`) passed output structures to the driver with `sType` zero, and enumerated
  arrays of such structures uninitialised. The driver reads `sType` and `pNext` of a structure it fills. Each now starts
  with its own `sType` and a null `pNext`.
- Added: `DescriptorSetLayout::new_push_descriptor`, and `DeviceMemory::map_range` (`vkMapMemory2`).
- Tests: `vkCmdPushDescriptorSet2` and a `maintenance5` device, run on AMD Radeon 610M and NVIDIA RTX 4070 Laptop; with the
  fix removed the `maintenance5` test fails on the returned `sType`.
