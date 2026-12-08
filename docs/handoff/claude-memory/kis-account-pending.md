---
name: kis-account-pending
description: KIS paper key works; minute backfill collector built 2026-10-21 (commit f452876); KOSPI full backfill to start; order/WS test pending
metadata:
  node_type: memory
  type: project
  originSessionId: d83d53f6-4fbf-4efa-88df-4060068b51df
  modified: 2026-10-19T01:26:30.390Z
---

As of 2026-10-19 the user has not yet opened the KIS account or received API keys. The whole MPS pipeline was built on synthetic data (`synthetic/<variant>/` under the data root) with KIS integration left as interfaces (collector schema, feed events, Broker).

Update 2026-10-21: the user opened a KIS brokerage account via the mobile app and asked how to connect the API. Next on their side: web ID registration, paper-trading signup, KIS Developers application, filling `.env` from `.env.example`.

Update 2026-10-21 16:10: paper-trading key in `.env` verified against openapivts (token, inquire-price, minute bars, inquire-balance VTTC8434R: 10,000,000 KRW cash, WS approval). First key pasted was a live key (EGW02007). Smoke script lives only in session scratchpad. Next: paper order place+cancel test during market hours, then formal KIS client in src/ with mocked tests.

Update 2026-10-21 evening: stage 2a/2b done — `src/mps/collect/kis_rest.py` (client), `kis_minute.py` (backfill), `kis_master.py` (kospi_code.mst), `scripts/collect_minute.py --kospi`. Measured: paper rate limit ~1 req/s (config 0.9); minute history reaches back to 2025-10-13 (373 days) and expires daily, so oldest days are urgent. KOSPI ST group = 913 symbols (802 common + 111 preferred). Still open: daily incremental job (2d), universe selection (2c remainder), paper order place/cancel test and WebSocket test during market hours (needs `websockets` install approval).

Update 2026-10-21 17:22: user narrowed minute collection to the union of monthly KOSPI top-200 by 20-day avg traded value (not volume, not today-only, to avoid look-ahead), plus 069500 (KODEX 200) as market context because KIS index minute history isn't available. Minute layout changed to raw/minute/<date>/part-*.parquet (50 symbols per part). Daily bars snapshot raw/daily/<fetch date>/. A detached chain (`scripts/collect_chain.sh 2025-10-01`) was left running after the daily run; tethering was expected to drop ~17:45, so on resume check logs/collect_*.log and rerun the chain. Old-layout Samsung folder raw/minute/005930/ (142 days) awaits user deletion (raw rule: I don't delete). Rerunning collect_daily on a new day starts a new snapshot (all 913 again, ~50 min).

**Why:** the user asked to build everything except KIS integration while waiting.
**How to apply:** when the account arrives, the next work is a KIS collector, a WebSocket feed and a KIS Broker behind the existing interfaces, plus confirming commission rate and tick/price-limit rules against real data. Related: [[tethering-small-units]]
