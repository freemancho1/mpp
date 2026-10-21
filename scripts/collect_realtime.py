"""KIS 실시간 체결·호가 수집 진입점 (모의투자 서버 WebSocket).

예: conda run -n ai_dev python scripts/collect_realtime.py
    conda run -n ai_dev python scripts/collect_realtime.py --symbols 005930,000660

- 대상: symbols.yaml 의 매매 종목(enabled) + config/kis.yaml realtime.context_symbols (시장 맥락)
- session_start 전에 띄우면 기다렸다가 시작하고, session_end 에 남은 레코드를 저장하고 끝낸다
- 결과: 데이터 루트 raw/ticks/<종목>/<날짜>/, raw/orderbook/<종목>/<날짜>/ (part parquet + ws-*.txt 원문)
- WebSocket 은 REST 호출 한도를 쓰지 않는다. 접속키 발급만 REST 1회
- 세션이 끊겨도 돌게 하려면 setsid nohup 으로 띄운다
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import _bootstrap  # noqa: F401
from websockets.asyncio.client import connect

from mps.collect import kis_ws as kw
from mps.collect.kis_rest import KisRestClient, load_credentials, load_kis_settings
from mps.common.config import load_paths, load_symbols
from mps.common.logging import setup_logging
from mps.common.timeutil import kst, now_kst


def _connect(url: str) -> connect:
    # KIS 는 자체 PINGPONG 을 쓴다. 라이브러리 ping 은 끄고 끊김은 recv 예외로 알아챈다
    return connect(url, ping_interval=None, open_timeout=10, close_timeout=5)


async def _main(symbols: list[str]) -> None:
    log = logging.getLogger("collect_realtime")
    paths = load_paths()
    settings = kw.load_realtime_settings()
    kis = load_kis_settings()
    if kis.mode != "paper":
        sys.exit(f"수집은 모의투자 서버에서만 돌린다 (trading_mode={kis.mode})")
    now = now_kst()
    if now.weekday() >= 5:
        sys.exit("주말에는 실행하지 않는다")
    start_at, stop_at = kst(now.date(), settings.session_start), kst(now.date(), settings.session_end)
    if now >= stop_at:
        sys.exit(f"오늘 수집 시간({settings.session_end})이 지났다")
    if now < start_at:
        log.info("%s 까지 기다린다", start_at.time())
        await asyncio.sleep((start_at - now).total_seconds())

    with KisRestClient(kis, load_credentials()) as client:
        approval = await asyncio.to_thread(client.approval_key)
    col = kw.RealtimeCollector(settings, symbols, paths["raw_ticks"], paths["raw_orderbook"])
    log.info("실시간 수집 시작: %s, %s 까지", ",".join(col.symbols), stop_at.time())
    stats = await col.run(_connect, kis.ws_url, approval, stop_at)
    log.info("끝: 메시지 %d, 체결 %d, 호가 %d (빈 호가 제외 %d), 해석 실패 %d, 재접속 %d, part %d",
             stats.messages, stats.ticks, stats.books, stats.book_dropped, stats.bad_records, stats.reconnects,
             stats.parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", help="쉼표로 구분한 종목코드 (기본: symbols.yaml + context_symbols)")
    args = ap.parse_args()
    setup_logging("collect_realtime", load_paths()["logs"])
    logging.getLogger("websockets").setLevel(logging.WARNING)
    if args.symbols:
        symbols = [c.strip() for c in args.symbols.split(",") if c.strip()]
    else:
        symbols = [s.code for s in load_symbols()] + list(kw.load_realtime_settings().context_symbols)
    asyncio.run(_main(symbols))


if __name__ == "__main__":
    main()
