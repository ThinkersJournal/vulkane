kind: **BREAKING**: the `naga` feature takes naga 31
---
`vulkane`'s optional `naga` dependency moves from 30 to 31.0.1. `vulkane::safe::naga::compile_glsl` takes a
`naga::ShaderStage`, so a caller of it must move to naga 31 with this release. A caller without the `naga` feature sees no change.

`vulkane-wgsl-emit` and `vulkane-wgsl-parse` test against naga 31.0.1. It still rejects `enable subgroups;` and still
accepts a barrier under divergent control, so the decline and the walker's own guard stay.
