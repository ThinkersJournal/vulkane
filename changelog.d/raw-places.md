kind: SPIR-V, GLSL, HLSL and MSL lower byte-addressed places
---
- Added (`vulkane-spirv-emit`): `Place::Raw` and `Place::AllocRaw` loads and stores at the base's own element type, as the
  element index `byte_offset >> log2(size)`. A type pun, a raw place in a viewed kernel and a raw atomic still decline.
  A misaligned or out-of-range offset is not checked on a device. Tested on NVIDIA and AMD devices; with the shift removed
  the test fails.
- Added (`vulkane-glsl-emit`, `vulkane-kernel-text`): the same two places through GLSL, for `I32`/`U32` accesses of the
  compute type, with the defaulted `Dialect::raw_index`. Tested on NVIDIA and AMD devices.
- Added (`vulkane-hlsl-emit`, `vulkane-msl-emit`): the same. HLSL is device-tested; MSL text is compiled by the Metal CI
  job and not run. WGSL still declines.
