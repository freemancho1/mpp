---
name: mppx-first-plan
description: 2026-12-08 mppx dropped; all work continues in mpp. APP KEY moves back to mpp once the user flips calls_enabled
metadata:
  type: project
---

2026-11-25 ~ 12-07: the user retyped mpp code in `~/projects/mppx` (reached common/timeutil + config only) and mppx held the APP KEY (mpp `config/kis.yaml` calls_enabled false).

2026-12-08: the user said hand-typing in mppx was too slow. mppx work stops; everything continues in mpp, starting with real KIS collection.
- The user flips mppx kis.yaml to false and mpp to true themselves. Never set both to true; don't flip mpp's value myself
- Still never call KIS from mpp while any mppx notebook/process might call it

**Why:** progress was too slow with hand-typing.
**How to apply:** no more "type this in mppx" guidance; build and run in mpp. Once the switch happens, update CLAUDE.md §1/§3 and the kis.yaml comment, and add a decisions note. Related: [[mpp-vs-mppx]], [[reset-2026-11-25]]
