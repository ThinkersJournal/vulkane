kind: SPIR-V lowers a type pun between I32, U32 and F32 through a byte-addressed place (ROADMAP 8h)
---
`vulkane-spirv-emit` lowers `Place::Raw` and `Place::AllocRaw` whose element type differs from the storage type, when
both are `I32`, `U32` or `F32`, as a bitcast. An `I32` or `U32` kernel may now have a local of the other signedness to
hold the value. A pun between sizes is still declined.
