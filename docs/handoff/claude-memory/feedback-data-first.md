---
name: feedback-data-first
description: No paper-trading runs until training data is fully collected and models are trained; focus on collection and training
metadata:
  type: feedback
---

On 2026-10-22 the user said paper trading (even a one-share place/cancel test) should wait until the training data is fully collected and model training is done. Focus on data collection and model training first.

**Why:** the order path is useless without a trained model, and KIS calls during market hours should go to data collection.
**How to apply:** don't propose running `scripts/paper_order_test.py` or engine paper runs yet. The KisBroker code (commits 846ce89, f8db298, 04f0577) stays as is, untested against the live paper server. Prioritize minute backfill speed, realtime data that can't be backfilled, and the training pipeline on real data. Related: [[progress-2026-10-22]], [[intraday-universe-plan]]
