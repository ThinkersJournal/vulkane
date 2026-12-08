kind: an ExternCall is declined by name in every `lower_module`
---
ROADMAP 8g. The five `lower_module`s refuse a reached `Stmt::ExternCall` naming the declaration and its bodies, through the
new `vulkane_kernel_text::declined_extern`. The `reference` kernel is not substituted: a call of it would not carry the
declared `sync` or `volatile` effects.
