kind: Tests for every Vulkan 1.4 feature bit (ROADMAP 4)
---
Test and documentation only; no API change. A unit test checks that each of the 21 Vulkan 1.4 `DeviceFeatures` setters
sets its own bit and no other. A device test creates a device with each reported bit and checks that an unreported one is
refused. Run on an NVIDIA RTX 4070 Laptop GPU (all 21 reported) and an AMD Radeon 610M (6 not reported).
