kind: **BREAKING**: an array passed as an argument of a device call is no longer supported
---
`lower_module` in the SPIR-V, GLSL, HLSL, MSL and WGSL emitters now declines a module in which a call passes a shared or private array of the entry as an argument, with the message "an array passed as an argument of a device call is not supported". Buffer arguments are unchanged. The tests that lowered such modules now check the refusal, and the two array cases are dropped from the Metal device and dump lists.
