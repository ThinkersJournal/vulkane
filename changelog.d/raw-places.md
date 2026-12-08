kind: SPIR-V lowers byte-addressed places
---
- Added (`vulkane-spirv-emit`): `Place::Raw` and `Place::AllocRaw` loads and stores at the base's own element type, as the
  element index `byte_offset >> log2(size)`. A type pun, a raw place in a viewed kernel and a raw atomic still decline.
  A misaligned or out-of-range offset is not checked on a device. Tested on NVIDIA and AMD devices; with the shift removed
  the test fails.
