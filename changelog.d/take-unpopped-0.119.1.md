kind: **BREAKING**: unpopped 0.119.1 and fishstringer 0.29.0; new text for the by-name refusals
---
**The emitters and parsers move to `unpopped`, `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c` `~0.119.1`, and to `fishstringer-slang-emit`, `fishstringer-slang-parse` and `fishstringer-kernels-source` `~0.29.0`.** A consumer of the kernel-layer emitters has to be on the same `unpopped` minor.

**The by-name refusal text changed.** `vulkane_kernel_text::DECLINED_434C`, `DECLINED_434C_EXT` and `DECLINED_539` now read `declined by name, board 434 C`, `declined by name, board 434 C extended` and `declined by name, board 539`, and the notes from `not_lowered_note` changed with them. Match on the constants, not on copied strings. Which statements are refused does not change.

Comments, READMEs, design notes, the ROADMAP and earlier CHANGELOG entries are reworded to describe behaviour.
