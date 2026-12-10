kind: test: the IR admits no float atomic `Min`/`Max` (ROADMAP 8d)
---
Tests and ROADMAP only. `unpopped`'s checker rejects `AtomicOp::Min` and `Max` on `F32` and `F64`, so no emitter has a
lowering to write; a test in `vulkane-spirv-emit` fails if that changes, with `Add` on the same kernel as its control.
