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
| `vkMapMemory2` | **no** | no | no |
| the other 15 | yes | no | no |

The other 15: `vkUnmapMemory2`, `vkGetDeviceImageSubresourceLayout`, `vkGetImageSubresourceLayout2`, `vkCopyMemoryToImage`,
`vkCopyImageToMemory`, `vkCopyImageToImage`, `vkTransitionImageLayout`, `vkCmdPushDescriptorSetWithTemplate`,
`vkCmdPushDescriptorSet2`, `vkCmdPushDescriptorSetWithTemplate2`,
`vkCmdSetLineStipple`, `vkCmdBindIndexBuffer2`, `vkGetRenderingAreaGranularity`, `vkCmdSetRenderingAttachmentLocations`,
`vkCmdSetRenderingInputAttachmentIndices`.

A typed wrapper takes the raw `Vk*Info` structure by reference, and panics if the command was not loaded.

## Feature bits (21)

All 21 bits of `VkPhysicalDeviceVulkan14Features` have a generated `DeviceFeatures::with_*` method. Apart from `with_maintenance6` (in `vulkan14_compute_live.rs`), none of those methods is
named in `vulkane/src`, `vulkane/tests` or `vulkane/examples`.

## Not measured

The tables are a reading of source and generated code. Only `vkCmdBindDescriptorSets2` and `vkCmdPushConstants2` were run
for this document: `vulkan14_compute_live.rs` passed on an AMD Radeon 610M and an NVIDIA RTX 4070 Laptop GPU (2026-12-07).

## What is left, in order for a compute consumer

1. A device test for `vkCmdPushDescriptorSet2` (its set layout needs the push-descriptor flag, which
   `DescriptorSetLayout::new` does not take), and one that enables `maintenance5`.
2. A typed wrapper for `vkMapMemory2`.
3. Host image copy (`vkCopyMemoryToImage` and the three beside it): image work, so after the compute items.
4. The graphics commands (line stipple, index buffer, rendering areas and attachments).
