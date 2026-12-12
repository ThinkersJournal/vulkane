kind: Buffers selected by a handle
---
`Stmt::BindlessLoad` and `Stmt::BindlessStore` now lower in the SPIR-V, GLSL, HLSL, WGSL and MSL emitters. The host contract does not change: the table entries are the kernel's own buffer parameters, bound where they already were, and no descriptor-indexing feature is needed. The handle is evaluated once and the access sits in the branch for its index. A handle that names no entry stores nothing and loads zero.

Verified on a device through SPIR-V, GLSL, WGSL and HLSL with a kernel whose value per thread tells which entry each load and store selected. MSL is checked as text.
