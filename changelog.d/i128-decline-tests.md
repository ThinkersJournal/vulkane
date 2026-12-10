kind: test: the out-of-`i64`-range constant refusal in the GLSL, MSL and HLSL emitters
---
Tests only. `ConstInt` carries an `i128`; only `vulkane-spirv-emit` tested the refusal of a `U64` constant above
`i64::MAX`. GLSL, MSL and HLSL now do too, each with a fitting constant as the control, and each fails if the shared
walker clamps the constant instead of refusing it. WGSL has no test: it has no 64-bit types, and the IR checker rejects
an out-of-range constant at the 32-bit ones.
