kind: kernel emitters lower `Print` in SPIR-V, GLSL and HLSL
---
`Stmt::Print` becomes `NonSemantic.DebugPrintf` in SPIR-V, `debugPrintfEXT` in GLSL and `printf` in HLSL. The device
needs `VK_KHR_shader_non_semantic_info` (core in Vulkan 1.3), and the text appears only while the Khronos validation
layer's debug printf is enabled.

Values of type `I32`, `U32`, `I64`, `U64` and `F32` are printed; cast anything else first. GLSL and HLSL take text of
printable ASCII and newlines. HLSL prints from integer kernels without scalar parameters. WGSL and MSL refuse `Print`.
`vulkane-kernel-text` gains `print_format`, `print_literal`, `PrintFormat` and `Dialect::print`.
