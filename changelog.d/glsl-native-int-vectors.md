kind: GLSL integer kernels keep packed values as native vectors
---
ROADMAP 8e. An `I32`/`U32` kernel whose packed values are used only through `Pack`, `Add`, `Sub`, `Mul` and `Extract` is written with `ivec2`/`ivec4` or `uvec2`/`uvec4` by `vulkane-glsl-emit`, through the vector seam of `unpopped` 0.80. Every other packed kernel is scalarized as before. `vulkane-kernel-text`'s `Dialect` gains two defaulted methods, `native_vectors` and `vector`. Device-tested bit-exact per lane on NVIDIA and AMD.
