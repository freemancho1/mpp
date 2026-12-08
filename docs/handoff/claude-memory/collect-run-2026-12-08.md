---
name: collect-run-2026-12-08
description: First real KIS collection in mpp started 2026-12-08 (probe ok, master ok, daily running detached); next steps and gotchas
metadata:
  type: project
---

2026-12-08: the user flipped mpp `config/kis.yaml` calls_enabled to true and edited mpp `.env`. The mppx folder still exists with calls_enabled true; nothing there runs.
- `catalog probe 005930 --day 2026-12-07` ok (paper token issued)
- `master`: KOSPI 2575 rows
- `daily` ran detached (setsid nohup, output `~/projects/datas/mpp/logs/collect_daily.out`, log `collect.log`). It stopped at 11:31 on a network drop after 39 symbols; restarted 13:07 and resumes from where it left off
- daily finished 14:41 (908 symbols, 258k rows); universe built (11 months 2026-02~12, 345 targets incl. 069500)
- 15:21 `minute --keep-going` launched detached on the live quote server at 8/s: 92,805 symbol-days (2025-11-03~2026-12-07), ~12.9h; it waits for blackout to end at 15:40. Output: `collect_minute.out`

Gotchas: `daily` has no --keep-going, so a network drop stops it and it must be rerun. A `pgrep -f "scripts/collect.py daily"` waiter matches its own shell: use the pattern `python scripts/collect[.]py`.

**Why:** a new session will pick up from here.
**How to apply:** check `collect.py status` and the log tail before doing anything; never start a second collector while one runs. Related: [[mppx-first-plan]], [[reset-2026-11-25]]
