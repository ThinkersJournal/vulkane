kind: internal: module cycles and size findings removed (ROADMAP 9b); no API or output change
---
No public path or behaviour changes, so there is nothing to migrate.

- `vulkane-kernel-text`: the `expr`/`module`/`scope`/`stmt` cycle is broken. What a device call binds moves to a leaf
  module `bind` (re-exported from the crate root as before), and `uses_collective` moves beside the other block queries.
- `vulkane-spirv-emit`: the `cast`/`operands`/`ops` cycle is broken (leaf modules `rte` and `ids`).
- Both statement walkers hand `Data` statements (and, in kernel-text, `Call`) to facet types.
- `vulkane`: each command sub-recorder imports the types only it names.
- `vulkan_gen`: the one undocumented public function is documented.
