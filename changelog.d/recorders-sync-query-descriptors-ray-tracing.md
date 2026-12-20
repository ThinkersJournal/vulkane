kind: **BREAKING**: `CommandBufferRecording` split by concern, part 2 of 2: barrier, query, descriptor-buffer and ray-tracing commands move to four sub-recorders
---
13 methods keep their names and signatures and move to a short-lived borrow (each takes `&mut` of the recording). Behaviour is unchanged. Use `rec.<accessor>().<same name>(..)`:

| Accessor (type) | Methods |
|---|---|
| `sync()` (`SyncRecorder`) | `memory_barrier`, `image_barrier`, `memory_barrier2`, `image_barrier2`, `buffer_barrier2` |
| `query()` (`QueryRecorder`) | `reset_query_pool`, `write_timestamp` |
| `descriptors()` (`DescriptorRecorder`) | `push_descriptor_set`, `bind_descriptor_buffers`, `set_descriptor_buffer_offsets` |
| `ray_tracing()` (`RayTracingRecorder`) | `build_acceleration_structure`, `bind_ray_tracing_pipeline`, `trace_rays` |

Before and after: `rec.memory_barrier(..)` becomes `rec.sync().memory_barrier(..)`. `CommandBufferRecording` now keeps only `end` and the eight accessors. Every in-repo caller (examples, tests, doc snippets) is updated. ROADMAP row 9b-api: the `CommandBufferRecording` split closes with this change; `GraphicsPipelineBuilder` follows in its own PR.
