kind: SPIR-V, GLSL and HLSL lower a type pun through a byte-addressed place (ROADMAP 8h)
---
`vulkane-spirv-emit` and `vulkane-glsl-emit` lower `Place::Raw` and `Place::AllocRaw` whose element type differs from
the storage type, when both are `I32`, `U32` or `F32`, as a bitcast; `vulkane-hlsl-emit` does so between `I32` and
`U32`. An `I32` or `U32` kernel may now have a local of the other signedness to hold the value.
`vulkane-kernel-text`'s `Dialect` gains `bitcast`, whose default declines. A pun between sizes is still declined, as is
any pun on MSL.
