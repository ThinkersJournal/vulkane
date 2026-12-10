kind: safe getters for the compute workgroup and shared-memory limits
---
`PhysicalDeviceProperties` gains `max_compute_work_group_size` (`[x, y, z]`), `max_compute_work_group_invocations`
and `max_compute_shared_memory_size`, so a caller can check a kernel's shape against the device without reading the
raw struct. A device test checks each against the minimum the Vulkan spec guarantees.
