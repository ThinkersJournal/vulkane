kind: WGSL lowers byte-addressed places, WGSL and MSL lower same-size type puns (ROADMAP 8h)
---
`vulkane-wgsl-emit` lowers `Place::Raw` and `Place::AllocRaw`, which it declined before, and a pun between `I32` and
`U32` through them (`bitcast`). `vulkane-msl-emit` lowers a pun between `I32`, `U32` and `F32` (`as_type`). A pun
between sizes is still declined. The WGSL kernels are compiled by naga and run on a device; the MSL ones run on the
hosted Metal device, which is not Apple hardware.

A byte-addressed load or store of a buffer that an atomic also touches is now spelled as an atomic access in WGSL and
MSL, as an element access of that buffer already was.
