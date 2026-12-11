kind: kernel emitters lower aggregate statements, `Sleep`, `MatVec` and `Sample`
---
`LetGroup`, `AssignGroup`, `StoreAggregate` and aggregate field reads are rewritten to scalar statements before any
emitter reads them. `Sleep` emits nothing. `MatVec` in a viewed `F32` kernel (one with a scalar parameter), with all
its places indexed by one 32-bit integer type, becomes a scalar loop that stores its results after reading every
operand. `vulkane-kernel-text` gains `rewrite_statements`, `rewrite_module_statements` and `Dialect::array_length`.

`Sample` of a rank-1 buffer is lowered by SPIR-V and GLSL in an `F32` kernel with no strided view and no device calls.
The extent is the length of the buffer's bound range, so bind exactly the buffer's elements, at least one. A coordinate
that is not finite, or past the 32-bit integer range, reads some element of the buffer. Rank 2 and the other backends
refuse it.

`Trap`, `Print` and `OuterAccumulate` are still refused by name (ROADMAP 9h). Verified by comparing each emitter's
output with the same kernel written in scalar statements, `MatVec`'s rewrite by running it on the CPU oracle, and
`Sample` by running it on a device against the CPU oracle.
