kind: Device test for Vulkan 1.4 host image copy (ROADMAP 4)
---
`vkTransitionImageLayout`, `vkCopyMemoryToImage`, `vkCopyImageToImage` and `vkCopyImageToMemory` are now run through the
generated `DeviceSafeExt` wrappers: texels are uploaded to one image, copied to a second and read back, with a control
that the second image held other bytes before the copy. Test only; no API change. Run on an NVIDIA RTX 4070 Laptop GPU;
the test skips on a device without `hostImageCopy` (an AMD Radeon 610M does).
