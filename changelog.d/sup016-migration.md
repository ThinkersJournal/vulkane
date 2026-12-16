kind: Per-file licence gate is CodeRipper's SUP-016 alone
---
The workflow's per-file licence check now runs only CodeRipper's SUP-016 (pinned to 0.52.4, configured by `[sup016]` in `.coderipper.toml`); the old `.github/spdx_gate.py` script, its two CI steps and its two `local_gates.py` rows are removed.
