kind: atomics in an MSL module with device calls
---
ROADMAP 8g. `vulkane_msl_emit::lower_module` no longer declines atomics: a buffer or shared array that any function of the
module applies an atomic to is an `atomic_*` pointer in every signature. `vulkane_kernel_text::Dialect` gains defaulted
`atomic_buffer_argument` and `atomic_array_argument`. The MSL is compiled and run by the Metal CI job only.
