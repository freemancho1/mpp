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
import datetime as dt
import logging
import sys

import _bootstrap  # noqa: F401
from websockets.asyncio.client import connect

from mps.collect import kis_ws
from mps.collect.kis_rest import KisApiError, KisRestClient, KisSettings, load_credentials, load_kis_settings
from mps.common.config import load_paths, load_symbols
from mps.common.logging import setup_logging
from mps.common.timeutil import kst, now_kst


# 접속키 발급이 실패했을 때 다시 시도하기까지 기다리는 시간 (초)
APPROVAL_RETRY_SECONDS = 60


def _connect(url: str) -> connect:
    # KIS 는 자체 PINGPONG 을 쓴다. 라이브러리 ping 은 끄고 끊김은 recv 예외로 알아챈다
    return connect(url, ping_interval=None, open_timeout=10, close_timeout=5)


async def _issue_approval_key(kis: KisSettings, stop_at: dt.datetime, log: logging.Logger) -> str | None:
    """접속키를 받을 때까지 APPROVAL_RETRY_SECONDS 마다 다시 시도한다. stop_at 이 지나면 None."""
    while now_kst() < stop_at:
        try:
            with KisRestClient(kis, load_credentials()) as client:
                # REST 호출은 블로킹이라 이벤트 루프 밖 스레드에서 한다
                return await asyncio.to_thread(client.approval_key)
        except KisApiError as e:
            log.warning("접속키 발급 실패 (%s), %d초 뒤 다시 시도", e, APPROVAL_RETRY_SECONDS)
            await asyncio.sleep(APPROVAL_RETRY_SECONDS)
    return None


async def _main(symbols: list[str]) -> None:
    log = logging.getLogger("collect_realtime")
    paths = load_paths()
    settings = kis_ws.load_realtime_settings()
    kis = load_kis_settings()
    if kis.mode != "paper":
        sys.exit(f"수집은 모의투자 서버에서만 돌린다 (trading_mode={kis.mode})")
    now = now_kst()
    if now.weekday() >= 5:
        sys.exit("주말에는 실행하지 않는다")
    # 오늘 수집 시간 (08:30~15:45). 일찍 띄우면 시작 시각까지 기다린다
    start_at, stop_at = kst(now.date(), settings.session_start), kst(now.date(), settings.session_end)
    if now >= stop_at:
        sys.exit(f"오늘 수집 시간({settings.session_end})이 지났다")
    if now < start_at:
        log.info("%s 까지 기다린다", start_at.time())
        await asyncio.sleep((start_at - now).total_seconds())

    # WebSocket 접속키 발급 (REST 1회). 네트워크가 끊겨 있으면 그날 수집을 통째로 잃지 않게 기다렸다 다시 시도한다
    approval_key = await _issue_approval_key(kis, stop_at, log)
    if approval_key is None:
        sys.exit("수집 시간이 끝날 때까지 접속키를 받지 못했다")
    collector = kis_ws.RealtimeCollector(settings, symbols, paths["raw_ticks"], paths["raw_orderbook"])
    log.info("실시간 수집 시작: %s, %s 까지", ",".join(collector.symbols), stop_at.time())
    stats = await collector.run(_connect, kis.ws_url, approval_key, stop_at)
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
        symbols = [code.strip() for code in args.symbols.split(",") if code.strip()]
    else:
        # 매매 종목(symbols.yaml) + 시장 맥락 종목(KODEX 200)
        symbols = ([symbol.code for symbol in load_symbols()]
                   + list(kis_ws.load_realtime_settings().context_symbols))
    asyncio.run(_main(symbols))


if __name__ == "__main__":
    main()
