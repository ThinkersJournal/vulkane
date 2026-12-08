kind: two private pass-through functions inlined; allocator pressure evaluation split out
---
ROADMAP 9b (MOD-008): `Pass::no` in `vulkane-kernel-text` and `val` in `vulkane-test-support` are inlined. No behaviour or API change.
ROADMAP 9b (MOD-004): the allocator's budget-pressure callback state and evaluation move to a private `PressureMonitor` type. No behaviour or API change.
