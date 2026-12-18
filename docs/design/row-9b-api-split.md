# Row 9b-api: splitting `Allocator`, `CommandBufferRecording` and `GraphicsPipelineBuilder` by concern

**Status (2026-12-17):** design and migration note only; **no code is changed by this document**. It closes nothing in ROADMAP row 9b-api
until the break it describes is scheduled and released. The four public pass-throughs (see the last section) are **not** decided here: they
are CireSnave's call, routed through the PM (pm-kernels, 2026-12-16).

**What was measured.** `origin/main` at 543cf955, public methods in the `impl` blocks of each type (a script over `vulkane/src/safe`, counting
top-level `pub fn` and `pub(crate) fn`): `Allocator` 22, `CommandBufferRecording` 38 (2 of them `pub(crate)`), `GraphicsPipelineBuilder` 15.
The CodeRipper MOD-005 counts in row 9b (34, 39, 38) count members of every kind (fields included), so they are larger; the two numbers are
not comparable. The move of each file into child modules (#209-#211) did not change either count, because a rule about a type counts the type.

## Goal and non-goals

Goal: each public type carries one concern, so a reader finds a method by asking what it does to the device, not by scanning 38 names.
Non-goals: no behaviour change, no new Vulkan feature, no rename of any method that keeps its type. Every method below keeps its name and
its signature apart from the receiver, so a migration is a mechanical edit.

## `CommandBufferRecording` (38 methods) into typed sub-recorders

The recording type keeps lifetime, `end`, and the handful of calls that belong to no stage. Each concern becomes a short-lived borrow that
takes `&mut CommandBufferRecording` and returns it on drop, so no command can outlive the recording.

| New recorder | Methods moved to it (current names) |
|---|---|
| `compute()` | `bind_compute_pipeline`, `bind_compute_descriptor_sets`, `dispatch`, `dispatch_indirect`, `push_constants` |
| `graphics()` | `bind_graphics_pipeline`, `bind_graphics_descriptor_sets`, `bind_vertex_buffers`, `bind_index_buffer`, `draw`, `draw_indexed`, `set_viewport`, `set_scissor` |
| `render()` | `begin_render_pass`, `begin_render_pass_ext`, `end_render_pass`, `begin_rendering`, `end_rendering` |
| `transfer()` | `fill_buffer`, `copy_buffer`, `copy_buffer_to_image`, `copy_image_to_buffer` |
| `sync()` | `memory_barrier`, `image_barrier`, `memory_barrier2`, `image_barrier2`, `buffer_barrier2` |
| `query()` | `reset_query_pool`, `write_timestamp` |
| `descriptors()` | `push_descriptor_set`, `bind_descriptor_buffers`, `set_descriptor_buffer_offsets` |
| `ray_tracing()` | `build_acceleration_structure`, `bind_ray_tracing_pipeline`, `trace_rays` |
| stays on `CommandBufferRecording` | `end`; the two `pub(crate)` helpers (`raw_cmd`, `device_dispatch`) |

Open choice, to be settled by whoever writes the code: `render()` could hold the `graphics()` calls that are only valid inside a pass.
The first cut should not do that, because the present API does not check pass state either, and a split is not the place to add a check.

Migration: `rec.dispatch(x, y, z)` becomes `rec.compute().dispatch(x, y, z)`; `rec.draw(..)` becomes `rec.graphics().draw(..)`. A
`#[deprecated]` forwarder on the old name for one minor would soften it, but the version policy treats a pre-1.0 minor as the major, so the
break itself is allowed to be a plain removal.

## `Allocator` (22 methods) by concern

| New facet | Methods |
|---|---|
| stays on `Allocator` | `new`, `new_with_options`, `clone_inner`, `allocate`, `free`, `create_buffer`, `create_image_2d`, `physical_device` |
| `budget()` | `statistics`, `query_budget`, `has_memory_budget_support`, `vram_budget`, `vram_used`, `would_fit`, `register_pressure_callback`, `unregister_pressure_callback` |
| `defrag()` | `build_defragmentation_plan`, `apply_defragmentation_plan` |
| `pools()` | `create_pool`, `destroy_pool`, `reset_pool`, `pool_statistics` |

The three facets already match the child modules `budget.rs`, `defrag.rs` and `pools.rs`, so the file layout and the API split agree.
After the split `Allocator` keeps 8 methods. `free` is the first public pass-through named in row 9b; its fate is below.

## `GraphicsPipelineBuilder` (15 methods)

This is a builder: its methods are the settings of one object, and a split into sub-builders would make a caller hold several values to make one
pipeline. The measured member count of 38 comes from its fields. The proposal is therefore **a different remedy**: group the fixed-function state
into plain value types that the builder takes (`RasterState` for `polygon_mode`, `cull_mode`, `front_face`, `depth_bias`; `DepthState` for
`depth_test`, `depth_compare_op`; `BlendState` for `alpha_blending`), each with a `Default`. The builder then keeps `new`, `stage`,
`vertex_input`, `viewport_extent`, `topology`, `color_attachment_count`, `dynamic_viewport_scissor`, `build` plus three setters taking those values,
and its fields fall from many scalars to a few structs. Old single-setter methods are removed in the same break. If the owner prefers to leave
the builder as it is and accept the finding, the other two splits stand without it.

## Order of work and checks

1. One PR per type, in the order `Allocator` (smallest, facets already exist), `CommandBufferRecording`, then the builder.
2. Each PR is labelled BREAKING and carries its migration table in the changelog fragment.
3. Verification per PR: `cargo semver-checks --baseline-rev origin/main` lists exactly the moved methods and nothing else; the whole
   `vulkane` test set passes through `gpu-run`; every in-repo caller (tests, examples, README snippets) compiles; `coderipper check MOD-005
   --profile extended` reports the type's count falling, with the control run on the unsplit tree.
4. Downstream cost: Fuel consumes vulkane from crates.io, so the break reaches it at publish time, not merge time (the PM publishes).
   The release note names the moved methods by old and new path.

## Decisions that are not ours

- **The four public pass-throughs: RULED, remove all four** (CireSnave, board 679 "A", 2026-12-17), in the same breaking minor as the three splits
  (`Allocator::free`, `PhysicalDevice::create_device`, `PhysicalDeviceGroup::create_device`, `TypeGenerator::generate_type_public`). Migration:

  | Removed | Replacement (same arguments, same `Result<Device>` / `vulkane::safe::Error`) |
  |---|---|
  | `Allocator::free(a)` | `drop(a)`: an `Allocation` frees itself on drop; the method only dropped its argument |
  | `physical.create_device(info)` | `Device::new(&physical, info)` (now `pub`) |
  | `group.create_device(info)` | `Device::new_group(&group, info)` (now `pub`) |
  | `TypeGenerator::generate_type_public(..)` (vulkan_gen) | `TypeGenerator::generate_type(..)` (now `pub`; same arguments) |
- **When** the break ships: "the next intended breaking minor" is a scheduling choice for the PM, not a dependency of the design.
