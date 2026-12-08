kind: BREAKING: SPIR-V kernels lower Fma as OpFmaKHR; RequiredFeatures gains shader_fma_f16/f32/f64
---
ROADMAP 8e. `vulkane-spirv-emit` lowers a kernel's `Fma`, scalar and vector, in `F16`, `F32` and `F64` kernels as
`OpFmaKHR` (`SPV_KHR_fma`), one rounding. The host enables `VK_KHR_shader_fma` and the `shaderFmaFloat*` feature of each
width `required_features` reports. `RequiredFeatures` has three new public fields, so a struct literal of it must name them.
