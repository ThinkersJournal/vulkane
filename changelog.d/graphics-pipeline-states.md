kind: **BREAKING**: `GraphicsPipelineBuilder` takes `RasterState`, `DepthState` and `BlendState`
---
`GraphicsPipelineBuilder` groups its fixed-function settings into three plain value types, each with a `Default`: `RasterState` (`polygon_mode`, `cull_mode`, `front_face`, `depth_bias: Option<DepthBias>`), `DepthState` (`test`, `write`, `compare_op`) and `BlendState` (`alpha_blending`). The builder takes them through `raster(..)`, `depth(..)` and `blend(..)`.

The seven single-setter methods are removed: `polygon_mode`, `cull_mode`, `front_face`, `depth_bias`, `depth_test`, `depth_compare_op` and `alpha_blending`.

| Old call | New call |
|---|---|
| `.cull_mode(m)` | `.raster(RasterState { cull_mode: m, ..Default::default() })` |
| `.polygon_mode(m)` / `.front_face(f)` | the same `RasterState` literal with `polygon_mode: m` / `front_face: f` |
| `.depth_bias(c, s, k)` | `RasterState { depth_bias: Some(DepthBias { constant: c, slope: s, clamp: k }), .. }` |
| `.depth_test(t, w)` | `.depth(DepthState { test: t, write: w, ..Default::default() })` |
| `.depth_compare_op(op)` | the same `DepthState` literal with `compare_op: op` |
| `.alpha_blending(b)` | `.blend(BlendState { alpha_blending: b })` |

Every in-repo caller (examples, doc snippets) is rewritten. Verified with `cargo check -p vulkane --all-targets`; the pipeline examples run in CI.
