kind: **BREAKING**: the four public pass-through methods removed (`Allocator::free`, `PhysicalDevice::create_device`, `PhysicalDeviceGroup::create_device`, `TypeGenerator::generate_type_public`)
---
Each of the four only forwarded to something else, so each is gone and the thing it forwarded to is the public call. Nothing else changes in behaviour.

| Removed | Use instead |
|---|---|
| `Allocator::free(a)` | `drop(a)`; an `Allocation` frees itself on drop |
| `physical.create_device(info)` | `Device::new(&physical, info)` (now `pub`; same `Result<Device, vulkane::safe::Error>`) |
| `group.create_device(info)` | `Device::new_group(&group, info)` (now `pub`; same result type) |
| `TypeGenerator::generate_type_public(..)` (`vulkan_gen`) | `TypeGenerator::generate_type(..)` (now `pub`; same arguments) |

Before and after for the common call: `let device = physical.create_device(DeviceCreateInfo { .. })?;` becomes `let device = Device::new(&physical, DeviceCreateInfo { .. })?;`, with `Device` imported from `vulkane::safe`. Every in-repo caller (examples, tests, README and doc snippets) is updated. ROADMAP row 9b-api: the four MOD-008 pass-through findings close with this change.
