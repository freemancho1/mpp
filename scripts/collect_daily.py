"""KIS 일봉 수집 진입점 (모의투자 서버).

예: conda run -n ai_dev python scripts/collect_daily.py --kospi
    conda run -n ai_dev python scripts/collect_daily.py --symbols 005930,000660

- 오늘(KST) 스냅숏 raw/daily/<오늘>/ 에 종목마다 lookback 기간 수정주가 일봉을 50종목씩 묶어 저장한다
- 같은 날 다시 실행하면 빠진 종목만 받는다. 거래일 장중(blackout)에는 실행하지 않는다
- --snapshot YYYY-MM-DD: 지난 스냅숏을 이어 받는다. 그 뒤로 끝난 거래일이 없을 때만 (예: 다음 날 장 시작 전)
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys

import _bootstrap  # noqa: F401

from collect_minute import _symbols
from mps.collect import kis_daily as kd
from mps.collect import kis_minute as km
from mps.collect.kis_rest import KisRestClient, load_credentials, load_kis_settings
from mps.common.config import load_paths
from mps.common.logging import setup_logging
from mps.common.timeutil import now_kst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kospi", action="store_true", help="KOSPI 주권 전체 (종목 마스터 기준, 시가총액 순)")
    ap.add_argument("--symbols", help="쉼표로 구분한 종목코드")
    ap.add_argument("--symbols-file", help="한 줄에 종목코드 하나 (# 뒤는 주석)")
    ap.add_argument("--ignore-blackout", action="store_true", help="장중에도 돌린다")
    ap.add_argument("--snapshot", type=dt.date.fromisoformat, help="이어 받을 지난 스냅숏 날짜 (기본: 오늘 새 스냅숏)")
    args = ap.parse_args()

    paths = load_paths()
    log = setup_logging("collect_daily", paths["logs"])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    kis = load_kis_settings()
    if kis.mode != "paper":
        sys.exit(f"수집은 모의투자 서버에서만 돌린다 (trading_mode={kis.mode})")
    minute_settings = km.load_backfill_settings()
    settings = kd.load_daily_settings()
    now = now_kst()
    if km.in_blackout(now, minute_settings) and not args.ignore_blackout:
        sys.exit("거래일 장중에는 실행하지 않는다 (--ignore-blackout 으로 무시)")
    symbols = _symbols(args, paths["raw_listing"], now.date())
    end = km.last_complete_day(now, minute_settings)
    snapshot = now.date()
    if args.snapshot is not None:
        snapshot = args.snapshot
        try:
            end = kd.resume_snapshot_end(paths["raw_daily"], snapshot, end)
        except ValueError as e:
            sys.exit(str(e))
    start = snapshot - dt.timedelta(days=settings.lookback_days)
    log.info("일봉 %d종목, %s~%s, 스냅숏 %s", len(symbols), start, end, snapshot)
    with KisRestClient(kis, load_credentials()) as client:
        res = kd.run_daily_backfill(client, symbols, paths["raw_daily"], snapshot, start, end, settings)
    log.info("끝: %s, 저장 %d, 빈 결과 %d, 오류 %d, 호출 %d", res.stopped, res.saved, res.empty, res.errors,
             res.calls)
    for sample in res.error_samples:
        log.info("  오류 예: %s", sample)
    if res.stopped != "done":
        sys.exit(1)


if __name__ == "__main__":
    main()
