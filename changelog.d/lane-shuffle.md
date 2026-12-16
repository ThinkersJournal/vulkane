kind: `Stmt::LaneShuffle` in SPIR-V, GLSL, HLSL, WGSL and MSL
---
A `LaneShuffle` (one thread reordering the lanes of a vector by a constant list) is lowered as one statement: each result local is assigned from the source lane the list names, all in the order of the list. The lane list stays a constant and no pass rewrites it. The HLSL emitter routes it to its own dialect because `fishstringer-slang-emit` declines it. `AtomicCasWeak` stays not lowered: its `stored` result is a `Bool` local, which no kernel walker here supports.

Verified: a 64-thread kernel (four values reordered by the list [3, 3, 0, 1], packed into one word so any other order gives other words) runs on a device through SPIR-V, GLSL and WGSL and matches the expected words; MSL and HLSL are checked as text.
