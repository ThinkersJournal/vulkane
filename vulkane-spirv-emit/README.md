# vulkane-spirv-emit

The SPIR-V compute-shader emitter for [Unpopped](https://crates.io/crates/unpopped), part of
[Vulkane](https://github.com/ThinkersJournal/vulkane). `SpirV` implements `unpopped::Backend`: it lowers a scalar
elementwise `OpDef` to a binary SPIR-V module and returns it as the kernel's word stream
(`GeneratedKernel::words()`), with the disassembly as `source`.

```rust,ignore
use unpopped::generate;
let kernel = generate(&op, &key, &vulkane_spirv_emit::SpirV);
let words: &[u32] = kernel.words().expect("the SPIR-V backend always supplies words");
```

Module shape: Vulkan 1.1 / SPIR-V 1.3, `LocalSize 256 1 1`, descriptor set 0 with `input0..` at bindings `0..n-1` and
`output` at binding `n`, no bounds guard (dispatch exactly `n / 256` groups). v1 scope and the declined set are in the
crate docs. Validate with `spirv-val --target-env vulkan1.1` before trusting a module.

## Declined by name (board 434 C and its extension)

This emitter targets non-NVIDIA hardware and does **not** lower these statements to hardware operations; it refuses them by name with a typed error: `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple` (board 434 C: decline by name for non-NVIDIA devices), and `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait` and `CopyUnpack` (board 434 C extended). `LaunchGrid` (board 539, its own text) makes fourteen. Status: `Backend::lower_kernel` refuses each of the fourteen by name with `LowerError::UnsupportedKernel` (the text carries `declined by name, board 434 C` for the four of board 434 C and `... board 434 C extended` for the seven of the extension), at the top level and inside `If`, `For` and `While` at any depth, and refuses every other kernel with the same unnamed typed error because this emitter does not lower kernel-layer kernels yet. `tests/patent_decline.rs` pins all fourteen names at six nesting shapes and has a control that an innocent kernel does not carry the marker. The walk (`src/patent_decline.rs`) matches every `Stmt` variant explicitly with no wildcard arm, so a new statement in `unpopped` fails to compile until it is classified.
