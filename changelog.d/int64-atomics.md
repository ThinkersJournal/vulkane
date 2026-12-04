kind: **BREAKING**: take unpopped ~0.69 and fishstringer ~0.19; 64-bit integer atomics in GLSL and HLSL
---
**BREAKING**: `unpopped` / `unpopped-vocab` / `unpopped-convert` move to `~0.69.0` and `fishstringer-*` to
`~0.19.0`; their types are in this project's public API.

`vulkane-glsl-emit`: `Glsl::lower_kernel` lowers `AtomicRmw` and `AtomicCas` in an `I64`/`U64` kernel through
`GL_EXT_shader_atomic_int64` (declared only when such a kernel has an atomic); they were a typed decline.

`vulkane-hlsl-emit`: an `I64`/`U64` kernel that `fishstringer-slang-emit` declines (for example `U64`, or a 64-bit
atomic) is now lowered by this crate's own dialect (`int64_t`/`uint64_t`, `Interlocked*`). A kernel the Slang
path already lowers is unchanged, and one neither takes keeps the Slang decline.

`vulkane-kernel-text`: `Dialect::atomic_rmw_lines` is a new provided method, for atomics spelled as statements.

The device must have `shaderInt64`, and `shaderBufferInt64Atomics` (buffers) or `shaderSharedInt64Atomics`
(workgroup arrays): the host's check. Relaxed order only. Verified through `glslangValidator` / `dxc` and
`spirv-val`, with contended updates of a buffer, and of a workgroup array (SPIR-V, GLSL, HLSL), exact on a device.

The `winit` dev-dependency uses `wayland-csd-adwaita-notitle`, which removes `ttf-parser` (RUSTSEC-2026-0192)
from the tree, so the `deny.toml` ignore is gone.
