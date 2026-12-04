kind: llvmpipe `f64` and CPU feature sets
---
Oracle results depend on the software driver's CPU feature set. On Mesa 25.2.8 `llvmpipe` with a CPU feature set short of
AVX2, `f64` `round` of -3.5, -0.0 and 1.5 and `trunc` of -0.0 differ from the host C result (reproduced with
`GALLIUM_OVERRIDE_CPU_CAPS=avx` or `sse4.1`; the default, AVX2 and AVX-512 settings pass). The `vulkane-spirv-emit` `f64`
device oracle reports exactly those four cells as unverified in that configuration and fails on anything else; CI now logs
the runner's CPU flags. Affected users: check those cases on the target device. No library code changes.
