---
name: resume-plan-2026-10-22
description: "What to do when the user says \"이어서 작업해줘\" after 2026-10-21 — ordered task list for KIS collection and next stages"
metadata:
  node_type: memory
  type: project
  originSessionId: d784cd57-2c52-4cef-8a97-06be2a3c7828
  modified: 2026-10-21T08:24:13.296Z
---

State at end of 2026-10-21 (last commit 49e67e3, 295 fast tests passing):
- Detached processes left running: daily collector (`collect_daily.py --kospi`, started 17:16, ETA ~18:07) and a waiter that then runs `bash scripts/collect_chain.sh 2025-10-01` (daily → build_universe → collect_minute). Tethering was expected to drop ~17:45-17:55, which stops collection (network) — data already saved stays.
- User deleted the old-layout `raw/minute/005930/` and `_empty.csv` at 17:15 (fine; dead days get re-probed).
- `notebooks/` move into `notebooks/1st_test/` was committed on 2026-10-22 at the user's request.

When the user says "이어서 작업해줘", do in order:
1. Check `git status`, `scripts/collect_status.py`, tails of `logs/collect_daily.log`, `logs/collect_minute.log`, `logs/collect_chain_run.out`; check no collector is running (`pgrep -af collect_`) before starting another (one APP KEY, ~1 req/s shared).
2. If daily snapshot incomplete: rerunning on a new day starts a new snapshot (913 symbols, ~50 min). Universe can use the 2026-10-21 snapshot if complete (`build_universe.py --snapshot 2026-10-21`). Then report union size and minute ETA.
3. Restart minute backfill outside 08:30–15:40 (or ask about `--ignore-blackout` since no engine runs yet — it would ~double daily throughput).
4. During market hours: paper order place+cancel test (1 share 005930, low limit price) — needs order code (`execution/` KIS broker) and tests for state transitions first.
5. Ask approval to install `websockets`, then realtime tick/orderbook collector for 005930 (raw/ticks, raw/orderbook) — can't be backfilled, so the sooner the better.
6. Later: daily routine (chain after close), price-adjustment check for minute bars using adjusted daily, stage 3 (sequence models) per [[intraday-universe-plan]]. Tag candidate `v0.2-kis-collector` after a full backfill pass.

**Why:** the user works over tethering with fixed cut-off times and asked to resume next day with a single "이어서 작업해줘". See [[tethering-small-units]], [[kis-account-pending]].
**How to apply:** start from step 1; keep each step small and committed.
