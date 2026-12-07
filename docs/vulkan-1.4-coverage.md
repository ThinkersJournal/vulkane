# Vulkan 1.4 coverage of `vulkane::safe` (ROADMAP row 4, issue #101)

Measured 2026-12-07 on the `day-next-launch-corpus` branch with the bundled `vk.xml` (header version 368). The command and
feature lists are `vk.xml`'s own (`VK_*_VERSION_1_4` and `VkPhysicalDeviceVulkan14Features`). The generated files were read
from the build's `OUT_DIR`; a search of `vulkane/src/safe` alone misses them, which is why the 2026-11-10 probe read low.

## Commands (19)

All 19 are in the raw bindings and in the thin extension traits (`DeviceExt`, `CommandBufferRecordingExt`; pointer arguments).

| Command | Typed wrapper (`*SafeExt`) | Hand-written method | Named in a test |
|---|---|---|---|
| `vkCmdPushDescriptorSet` | yes | `push_descriptor_set` | yes (`tier2_extensions_test.rs`) |
| `vkMapMemory2` | **no** | no | no |
| the other 17 | yes | no | no |

The other 17: `vkUnmapMemory2`, `vkGetDeviceImageSubresourceLayout`, `vkGetImageSubresourceLayout2`, `vkCopyMemoryToImage`,
`vkCopyImageToMemory`, `vkCopyImageToImage`, `vkTransitionImageLayout`, `vkCmdPushDescriptorSetWithTemplate`,
`vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2`, `vkCmdPushDescriptorSetWithTemplate2`,
`vkCmdSetLineStipple`, `vkCmdBindIndexBuffer2`, `vkGetRenderingAreaGranularity`, `vkCmdSetRenderingAttachmentLocations`,
`vkCmdSetRenderingInputAttachmentIndices`.

A typed wrapper takes the raw `Vk*Info` structure by reference, and panics if the command was not loaded.

## Feature bits (21)

All 21 bits of `VkPhysicalDeviceVulkan14Features` have a generated `DeviceFeatures::with_*` method. None of those methods is
named in `vulkane/src`, `vulkane/tests` or `vulkane/examples`.

## Not measured

Whether any of these calls works on a device; this is a reading of source and generated code.

## What is left, in order for a compute consumer

1. Device tests for what exists: enable `maintenance5`, `maintenance6` and `push_descriptor` through `DeviceFeatures`, then
   call `vkCmdPushConstants2`, `vkCmdBindDescriptorSets2` and `vkCmdPushDescriptorSet2` in a compute dispatch.
2. A typed wrapper for `vkMapMemory2`.
3. Host image copy (`vkCopyMemoryToImage` and the three beside it): image work, so after the compute items.
4. The graphics commands (line stipple, index buffer, rendering areas and attachments).
