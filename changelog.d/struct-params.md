kind: struct parameters of scalar fields in the SPIR-V, GLSL, WGSL and MSL kernel emitters
---
A `ParamKind::Struct` whose fields are `I32` or `U32` scalars is lowered in a viewed kernel (the SPIR-V, GLSL, WGSL and MSL emitters): each field becomes a field `p<i>_<k>` of the params block, in field order, and its local takes that value at entry. The layout records offsets, size and alignment only. The HLSL emitter keeps its named decline of a struct parameter (the Slang path is fishstringer's).

Verified: the `params_block_i32` case of the shared launch corpus (two fields bound to different values through operations that do not commute) is now lowered by those four emitters instead of listed as a decline; its device run is compared with the oracle.
