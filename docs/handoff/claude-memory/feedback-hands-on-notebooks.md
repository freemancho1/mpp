---
name: feedback-hands-on-notebooks
description: User learns by typing and running code; review via notebooks/2nd_real step notebooks, new features built together in notebooks first
metadata:
  type: feedback
---

On 2026-10-22 the user said they can't check work they only hear about; they understand by writing and running code themselves. Choices:
- Practice notebooks: complete cells with explanations that the user types and runs (not fill-in-the-blank, not from-scratch).
- New features (longer daily history, sequence models, ...): build together in a notebook first, then move settled code into `src/` with tests.

**Why:** earlier the work went faster than the user could follow; the 10-21 step notebooks (`notebooks/1st_test/`) worked and found three bugs.
**How to apply:** small steps, explain what and why before writing code, one notebook per stage in `notebooks/2nd_real/`, read only saved files there (no KIS calls while the backfill uses the key), and wait for the user to finish checking before the next stage. Related: [[progress-2026-10-22]]
