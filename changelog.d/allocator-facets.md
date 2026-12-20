kind: **BREAKING**: `Allocator` split by concern; 14 methods move to three facets (`budget()`, `defrag()`, `pools()`)
---
`Allocator` keeps construction, `allocate`, `create_buffer`, `create_image_2d`, `clone_inner` and `physical_device`. The other 14 methods keep their names and signatures and move to a short-lived borrow returned by one of three accessors. Behaviour is unchanged.

| Old call | New call |
|---|---|
| `a.statistics()`, `a.query_budget()`, `a.has_memory_budget_support()`, `a.vram_budget()`, `a.vram_used()`, `a.would_fit(..)`, `a.register_pressure_callback(..)`, `a.unregister_pressure_callback(..)` | `a.budget().<same name>(..)` (type `AllocatorBudget`) |
| `a.build_defragmentation_plan(..)`, `a.apply_defragmentation_plan(..)` | `a.defrag().<same name>(..)` (type `AllocatorDefrag`) |
| `a.create_pool(..)`, `a.destroy_pool(..)`, `a.reset_pool(..)`, `a.pool_statistics(..)` | `a.pools().<same name>(..)` (type `AllocatorPools`) |

Before and after: `let stats = allocator.statistics();` becomes `let stats = allocator.budget().statistics();`. Every in-repo caller (examples, tests, doc snippets) is updated. ROADMAP row 9b-api: the `Allocator` part closes with this change; `CommandBufferRecording` and `GraphicsPipelineBuilder` follow in their own PRs.
