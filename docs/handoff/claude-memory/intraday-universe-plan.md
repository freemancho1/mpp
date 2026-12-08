---
name: intraday-universe-plan
description: 2026-10-20 approved plan (intraday close + 200-stock training universe + sequence/DL models) and how far it got
metadata:
  node_type: memory
  type: project
  originSessionId: 8106db8a-6853-4b7c-8dc9-0241e321ff6e
  modified: 2026-10-20T08:59:45.020Z
---

On 2026-10-20 the user approved a plan in `/home/freeman/.claude/plans/fluttering-hugging-feather.md`:
- close every position at market close (force_close_time "15:15")
- train on a universe of ~200 stocks ranked by traded value (minute bars only), kept separate from the trading symbols (N<10)
- entry and exit models built on minute-bar sequences: HGB baseline first, then 1D-CNN and Transformer

Progress:
- Stage 1 is done (2026-10-21): code commit 04bdde7, docs commit f8b74ec (decision record, README, CLAUDE.md). swing-s7 `intraday-v1` backtest and a 15-day replay showed nothing held after 15:15. All 228 tests pass.
- Next is stage 2: universe config and selection, minute-bar storage, and the multi-symbol synthetic bar generator. The new data folders (`raw/minute/`, `raw/listing/`, `universe/`) need the user's approval first.

**Why:** the user stopped mid-task on 2026-10-20 and plans to resume the next day.
**How to apply:** start stage 2 after getting folder approval. See [[tethering-small-units]] and [[kis-account-pending]].
