kind: Device tests for the remaining Vulkan 1.4 commands (ROADMAP 4)
---
Every one of the 19 Vulkan 1.4 commands is now named in a device test. Test and documentation only; no API change.

- Host image copy (`vkTransitionImageLayout`, `vkCopyMemoryToImage`, `vkCopyImageToImage`, `vkCopyImageToMemory`):
  texels are uploaded to one image, copied to a second and read back. The test skips without `hostImageCopy`.
- Both push-descriptor template commands, each writing its own buffer; `vkUnmapMemory2`;
  `vkGetImageSubresourceLayout2` against the answer without an image; `vkGetRenderingAreaGranularity`.
- New `vulkan14_graphics_live.rs`, reading pixels back: `vkCmdBindIndexBuffer2` draws the triangle at its offset,
  `vkCmdSetLineStipple` leaves gaps in a line, and `vkCmdSetRenderingAttachmentLocations` swaps which attachment each
  shader output reaches. `vkCmdSetRenderingInputAttachmentIndices` is recorded with the default mapping only.

Run on an NVIDIA RTX 4070 Laptop GPU.
