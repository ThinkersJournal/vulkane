kind: **BREAKING**: `CommandBufferRecording` split by concern, part 1 of 2: compute, graphics, render and transfer commands move to four sub-recorders
---
22 methods keep their names and signatures and move to a short-lived borrow (each takes `&mut` of the recording, so no command can outlive it). Behaviour is unchanged. Use `rec.<accessor>().<same name>(..)`:

| Accessor (type) | Methods |
|---|---|
| `compute()` (`ComputeRecorder`) | `bind_compute_pipeline`, `bind_compute_descriptor_sets`, `dispatch`, `dispatch_indirect`, `push_constants` |
| `graphics()` (`GraphicsRecorder`) | `bind_graphics_pipeline`, `bind_graphics_descriptor_sets`, `bind_vertex_buffers`, `bind_index_buffer`, `draw`, `draw_indexed`, `set_viewport`, `set_scissor` |
| `render()` (`RenderRecorder`) | `begin_render_pass`, `begin_render_pass_ext`, `end_render_pass`, `begin_rendering`, `end_rendering` |
| `transfer()` (`TransferRecorder`) | `fill_buffer`, `copy_buffer`, `copy_buffer_to_image`, `copy_image_to_buffer` |

Before and after: `rec.dispatch(x, y, z)` becomes `rec.compute().dispatch(x, y, z)`. The barrier, query, descriptor-buffer and ray-tracing methods move in the next change. The generated `CommandBufferRecordingExt` `vkCmd*` methods are unchanged. Every in-repo caller (examples, tests, doc snippets) is updated. ROADMAP row 9b-api: part of the `CommandBufferRecording` split.
