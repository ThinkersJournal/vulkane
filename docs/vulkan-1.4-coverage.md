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

All 21 bits of `VkPhysicalDeviceVulkan14Features` have a generated `DeviceFeatures::with_*` method, and each is named in
two tests. A unit test in `safe/features.rs` checks that each method sets its own field and no other.
`every_reported_vulkan14_feature_bit_can_be_enabled` (`vulkan14_compute_live.rs`) creates a device with each bit the
driver reports, checks that each bit it does not report is refused with `VK_ERROR_FEATURE_NOT_PRESENT`, then creates one
device with every reported bit. On 2026-12-09 the NVIDIA GPU reported all 21; the AMD 610M did not report
`rectangularLines`, `smoothLines`, `stippledRectangularLines`, `stippledSmoothLines`, `pipelineProtectedAccess` or
`hostImageCopy`.

Enabling a bit shows that the device accepts it, not that the feature behaves as specified.

## Not measured

Whether a typed wrapper's signature is the best one: the tables say what exists and what has been run.

The compute tests passed on an AMD Radeon 610M and an NVIDIA RTX 4070 Laptop GPU on 2026-12-07
(`vkCmdBindDescriptorSets2`, `vkCmdPushConstants2`, `vkCmdPushDescriptorSet2`, `vkGetDeviceImageSubresourceLayout`,
`vkMapMemory2`). The rest were run on 2026-12-09 on the NVIDIA GPU only, with `VK_LAYER_KHRONOS_validation` reporting
nothing for the template, unmap, layout, granularity and graphics tests. The graphics tests
also passed on the AMD GPU that day, with nothing reported.

`vkCmdSetRenderingInputAttachmentIndices` is run with the identity mapping and a swapped one, and a shader reads the
expected attachment each time (NVIDIA RTX 4070 Laptop GPU and AMD Radeon 610M, 2026-12-09). The descriptor changes with
the mapping, as Vulkan requires, so the test does not show that the driver acts on the mapping. With the descriptor
deliberately left on the old image, the NVIDIA GPU read that image and `VK_LAYER_KHRONOS_validation` 1.4.350 reported
nothing, although it did report a barrier flag removed from the same test.

## What is left

1. An observation that depends on the `vkCmdSetRenderingInputAttachmentIndices` mapping alone. A valid program's
   descriptor names the same image as the mapping, so a test of this kind cannot separate the two.
