kind: HLSL math table completed; tests for the 0.166 declines
---
`vulkane-hlsl-parse` also maps `log2`, `log10`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `sign`, `rcp` and `fmod` (the truncated remainder).
`max`, `min` and `ldexp` stay residue on purpose. Tests now cover every mapping, one lift through `HLSL`, the refusal of each
of the seven new statements in every emitter, and the reason for each declined launch-corpus case. Follows the review of #273.
