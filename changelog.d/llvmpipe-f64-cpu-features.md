kind: llvmpipe `f64` and CPU feature sets
---
Oracle results depend on the software driver's CPU feature set. On Mesa 25.2.8 `llvmpipe` on a CPU feature set without
AVX-512, `f64` `round` of -3.5, -0.0 and 1.5 and `trunc` of -0.0 differ from the host C result (seen on an AMD EPYC 7763, which
has AVX2; reproduced with `GALLIUM_OVERRIDE_CPU_CAPS=avx` or `sse4.1`; an AVX-512 host passes). The `vulkane-spirv-emit` `f64`
device oracle reports exactly those four cells as unverified in that configuration and fails on anything else; CI now logs
the runner's CPU flags. Affected users: check those cases on the target device. No library code changes.
