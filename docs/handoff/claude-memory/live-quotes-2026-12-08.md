---
name: live-quotes-2026-12-08
description: 2026-12-08 decision: quote collection may use KIS live server read-only via .env QUOTE_SERVER; orders stay paper; pending user steps
metadata:
  type: project
---

On 2026-12-08 the user approved collecting quotes from the KIS live server because the paper server allows only ~1 call/s, so the minute backfill would take days. Commits 7f496ff..e19e66b.
- `.env QUOTE_SERVER=PAPER|LIVE` (default PAPER) and `KIS_QUOTE_APP_KEY/SECRET` (live key, no account). The user writes them; Claude never reads `.env`
- `collect/quotes.py quote_client()` builds a read-only client: only the daily and minute TRs are allowed, and anything else raises `KisReadOnlyError` before any HTTP. A live-mode `KisRestClient` can't be built without an allowlist
- Live rate measured with notebook 8 on 2026-12-08: sporadic EGW00201 (1-2 per 30 calls); throughput is latency-bound at ~10/s → `servers.live.requests_per_second: 8` (commit d31e35b). Values matched between paper and live
- CLAUDE.md section 8 now has this exception; decision record `docs/decisions/2026-12-08-live-quotes.md`

Done by 2026-12-08 15:00: user has the live key in .env and QUOTE_SERVER=LIVE; daily finished (908 symbols). Next: `universe` → `minute --keep-going`. Minute blackout is unchanged; revisit when live trading starts.

**Why:** speed; quote data is identical KRX data, so nothing needs re-downloading when trading goes live.
**How to apply:** never widen QUOTE_TR_IDS to order/account TRs; orders remain paper-only. Related: [[collect-run-2026-12-08]], [[mppx-first-plan]]
