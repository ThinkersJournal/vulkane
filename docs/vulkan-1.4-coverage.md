# Vulkan 1.4 coverage of `vulkane::safe` (ROADMAP row 4, issue #101)

Measured 2026-12-07 on the `day-next-launch-corpus` branch with the bundled `vk.xml` (header version 368). The command and
feature lists are `vk.xml`'s own (`VK_*_VERSION_1_4` and `VkPhysicalDeviceVulkan14Features`). The generated files were read
from the build's `OUT_DIR`; a search of `vulkane/src/safe` alone misses them, which is why the 2026-11-10 probe read low.

## Commands (19)

All 19 are in the raw bindings and in the thin extension traits (`DeviceExt`, `CommandBufferRecordingExt`; pointer arguments).

| Command | Typed wrapper (`*SafeExt`) | Hand-written method | Named in a test |
|---|---|---|---|
| `vkCmdPushDescriptorSet` | yes | `push_descriptor_set` | yes (`tier2_extensions_test.rs`) |
| `vkCmdBindDescriptorSets2`, `vkCmdPushConstants2` | yes | no | yes (`vulkan14_compute_live.rs`) |
| `vkCmdPushDescriptorSet2`, `vkGetDeviceImageSubresourceLayout` | yes | no | yes (`vulkan14_compute_live.rs`) |
| `vkMapMemory2` | **no** | `DeviceMemory::map_range` | yes (`vulkan14_compute_live.rs`) |
| `vkCopyMemoryToImage`, `vkCopyImageToMemory`, `vkCopyImageToImage`, `vkTransitionImageLayout` | yes | no | yes (`vulkan14_compute_live.rs`) |
| `vkUnmapMemory2`, `vkGetImageSubresourceLayout2`, `vkGetRenderingAreaGranularity` | yes | no | yes (`vulkan14_compute_live.rs`) |
| `vkCmdPushDescriptorSetWithTemplate`, `vkCmdPushDescriptorSetWithTemplate2` | yes | no | yes (`vulkan14_compute_live.rs`) |
| `vkCmdBindIndexBuffer2`, `vkCmdSetLineStipple` | yes | no | yes (`vulkan14_graphics_live.rs`) |
| `vkCmdSetRenderingAttachmentLocations`, `vkCmdSetRenderingInputAttachmentIndices` | yes | no | yes (`vulkan14_graphics_live.rs`) |

A typed wrapper takes the raw `Vk*Info` structure by reference, and panics if the command was not loaded.

## Feature bits (21)

All 21 bits of `VkPhysicalDeviceVulkan14Features` have a generated `DeviceFeatures::with_*` method. Seven are named in a
test: `with_maintenance5`, `with_maintenance6`, `with_push_descriptor`, `with_host_image_copy`
(`vulkan14_compute_live.rs`), and `with_dynamic_rendering_local_read`, `with_bresenham_lines`,
`with_stippled_bresenham_lines` (`vulkan14_graphics_live.rs`). The other 14 are not named in `vulkane/src`,
`vulkane/tests` or `vulkane/examples`.

## Not measured

Whether a typed wrapper's signature is the best one: the tables say what exists and what has been run.

The compute tests passed on an AMD Radeon 610M and an NVIDIA RTX 4070 Laptop GPU on 2026-12-07
(`vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2`, `vkGetDeviceImageSubresourceLayout`,
`vkMapMemory2`). The rest were run on 2026-12-09 on the NVIDIA GPU only, with `VK_LAYER_KHRONOS_validation` reporting
nothing for the template, unmap, layout, granularity and graphics tests.

`vkCmdSetRenderingInputAttachmentIndices` is recorded with the default mapping, so its test shows that the command is
accepted, not that a shader reads a different attachment.

## What is left

1. The 14 feature bits no test names.
2. `vkCmdSetRenderingInputAttachmentIndices` with a mapping that a shader can observe.
