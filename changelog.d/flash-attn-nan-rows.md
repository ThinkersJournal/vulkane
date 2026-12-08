kind: Fix: the FlashAttention kernels give a NaN row for a NaN score
---
`vulkane-kernels-source`: the nine `flash_attn_*` forward, split and combine kernels now write a NaN output row when an
admissible score of that row is NaN. The nine, and a one-line `// compile:` directive in `matvec_cols.glsl`, are taken
from Fuel (`fuel-kernels-source` at `66e16c9af`; the NaN handling is Fuel commit `f506ab0c8`). `kernels/compile.sh` now
honours that directive, so the split, combine and `matvec_cols` kernels are built for `vulkan1.0`; every other file is
still built for `vulkan1.1`. All 27 files compile and the ten changed ones pass `spirv-val`. The NaN behaviour has a
device test in Fuel; it was not run in this repository.

CI: the portfolio checks now install CodeRipper 0.48.21 (was 0.48.1).
