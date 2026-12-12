kind: **BREAKING**: `unpopped` 0.115.1 and `fishstringer` 0.27
---
The `unpopped` crates move from 0.112 to 0.115.1 and the `fishstringer` crates from 0.26 to 0.27. Their types are part of the public API of these crates, so a consumer must move with them.

`Stmt::LoadGroup` lowers in the SPIR-V, GLSL, HLSL, WGSL and MSL emitters to one load per member; a test holds its emitted code byte-equal to the hand-written loads.

`tools/stamp-version.py` no longer renames a registry copy of a workspace crate in `Cargo.lock`.
