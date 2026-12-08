---
name: review-findings-pending
description: 2026-10-21 exit/engine fixes done; 2026-10-22 user decided label min win return, neutral small wins for loss streak, breakeven retune at real-data validation
metadata:
  type: project
---

2026-10-21 fixes (commits 28bcacc, 757aed4, fe3f634; `docs/decisions/2026-10-21-exit-and-engine-fixes.md`) made breakeven exits count as tiny wins (label win rate 18% → 33%, swing-s7 intraday-v2 worse).

User decisions 2026-10-22:
- Label win = net return after costs > a configurable minimum (proposed +0.1%). Keep the raw net return for regression too.
- Consecutive-loss rule: trades at or below that minimum are neutral (don't add to the streak, don't reset it). Risk logic, approved by the user.
- breakeven_trigger_atr: keep the current value; compare a few candidates during real-data walk-forward and record n_configs_tested.

**Why:** tiny breakeven wins were inflating win rate and resetting the loss streak.
**How to apply:** implement the first two in labels/risk with tests and a decision record; tuning waits for real data. See [[progress-2026-10-22]].
