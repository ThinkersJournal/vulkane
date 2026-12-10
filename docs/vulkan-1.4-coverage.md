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
| the other 9 | yes | no | no |

The other 9: `vkUnmapMemory2`, `vkGetImageSubresourceLayout2`, `vkCmdPushDescriptorSetWithTemplate`,
`vkCmdPushDescriptorSetWithTemplate2`,
`vkCmdSetLineStipple`, `vkCmdBindIndexBuffer2`, `vkGetRenderingAreaGranularity`, `vkCmdSetRenderingAttachmentLocations`,
`vkCmdSetRenderingInputAttachmentIndices`.

A typed wrapper takes the raw `Vk*Info` structure by reference, and panics if the command was not loaded.

## Feature bits (21)

All 21 bits of `VkPhysicalDeviceVulkan14Features` have a generated `DeviceFeatures::with_*` method. Apart from `with_maintenance5`, `with_maintenance6`, `with_push_descriptor` and `with_host_image_copy` (in `vulkan14_compute_live.rs`), none of those methods is
named in `vulkane/src`, `vulkane/tests` or `vulkane/examples`.

## Not measured

The tables are a reading of source and generated code. Only `vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2`, `vkGetDeviceImageSubresourceLayout` and `vkMapMemory2` were run
for this document: `vulkan14_compute_live.rs` passed on an AMD Radeon 610M and an NVIDIA RTX 4070 Laptop GPU (2026-12-07).
The four host image copy commands were run later (2026-12-09) on the NVIDIA GPU only: the AMD Radeon 610M does not report
`hostImageCopy`, so the test skips there.

## What is left, in order for a compute consumer

1. The graphics commands (line stipple, index buffer, rendering areas and attachments).
