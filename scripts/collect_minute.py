"""KIS 1분봉 백필 진입점 (모의투자 서버).

예: conda run -n ai_dev python scripts/collect_minute.py --kospi
    conda run -n ai_dev python scripts/collect_minute.py --symbols 005930
    conda run -n ai_dev python scripts/collect_minute.py --symbols-file kospi.txt --dry-run
    conda run -n ai_dev python scripts/collect_minute.py --symbols 005930 --start 2026-10-01 --max-tasks 10

- 가장 오래된 날짜부터, 같은 날짜 안에서는 기준 종목(삼성전자)을 먼저, 나머지는 주어진 종목 순서로 받는다
- 이미 저장된 종목·날짜와 빈 결과로 기록된 것은 건너뛴다. 끊기면 같은 명령을 다시 실행하면 이어 받는다
- --kospi: 오늘 KIS 종목 마스터를 raw/listing/ 에 받아 KOSPI 주권(보통주·우선주) 전체를 시가총액 순으로 받는다
- 결과는 데이터 루트 raw/minute/ 아래에만 추가한다. 로그는 logs/collect_minute.log
- 거래일 장중(blackout, config/kis.yaml)에는 멈춘다
- --keep-going: 멈춰도 스스로 다시 시작한다. blackout 이면 끝날 때까지, 네트워크·호출 한도면 retry_wait_minutes 뒤.
  다 받으면(또는 종목 오류가 계속되면) 끝난다. 세션·테더링이 끊겨도 수집을 이어 가려고 setsid nohup 으로 띄운다
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from mps.collect import kis_master as kmst
from mps.collect import kis_minute as km
from mps.collect.kis_rest import KisApiError, KisRestClient, KisSettings, load_credentials, load_kis_settings
from mps.common.config import load_paths
from mps.common.logging import setup_logging
from mps.common.timeutil import now_kst


def _symbols(args: argparse.Namespace, listing_dir: Path, today: dt.date) -> list[str]:
    codes: list[str] = []
    if args.kospi:
        ms = kmst.load_master_settings()
        master = kmst.load_kospi_master(kmst.download_kospi_master(listing_dir, today, ms.kospi_url))
        codes += kmst.collect_symbols(master, ms.collect_groups)
    if args.symbols:
        codes += [c.strip() for c in args.symbols.split(",") if c.strip()]
    if args.symbols_file:
        lines = Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
        codes += [ln.split("#")[0].strip() for ln in lines if ln.split("#")[0].strip()]
    bad = [c for c in codes if not (len(c) == 6 and c.isalnum())]
    if bad or not codes:
        sys.exit(f"종목코드가 없거나 잘못되었습니다: {bad or '(없음)'}")
    return list(dict.fromkeys(codes))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kospi", action="store_true", help="KOSPI 주권 전체 (종목 마스터 기준, 시가총액 순)")
    ap.add_argument("--symbols", help="쉼표로 구분한 종목코드 (순서 = 같은 날짜 안의 수집 순서)")
    ap.add_argument("--symbols-file", help="한 줄에 종목코드 하나 (# 뒤는 주석)")
    ap.add_argument("--start", type=dt.date.fromisoformat, help="시작 날짜 (기본: 오늘 - lookback_days)")
    ap.add_argument("--end", type=dt.date.fromisoformat, help="끝 날짜 (기본: 분봉이 다 나온 마지막 날)")
    ap.add_argument("--max-tasks", type=int, default=None, help="이번 실행에서 받을 종목·날짜 수 상한")
    ap.add_argument("--dry-run", action="store_true", help="받을 양만 계산하고 분봉은 받지 않는다")
    ap.add_argument("--recheck-empty", action="store_true", help="빈 결과로 기록된 종목·날짜도 다시 묻는다")
    ap.add_argument("--keep-going", action="store_true",
                    help="멈춰도 다시 시작 (blackout 은 끝날 때까지, 네트워크·호출 한도는 retry_wait_minutes 뒤)")
    ap.add_argument("--ignore-blackout", action="store_true",
                    help="장중에도 돌린다 (매매 엔진이 같은 키를 쓰지 않을 때만)")
    args = ap.parse_args()

    paths = load_paths()
    log = setup_logging("collect_minute", paths["logs"])
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = km.load_backfill_settings()
    kis = load_kis_settings()
    if kis.mode != "paper":
        sys.exit(f"백필은 모의투자 서버에서만 돌린다 (trading_mode={kis.mode})")
    symbols = km.order_symbols(_symbols(args, paths["raw_listing"], now_kst().date()), settings.calendar_symbol)
    while True:
        try:
            stopped = _run_once(args, symbols, settings, kis, paths["raw_minute"], log)
        except KisApiError as e:  # 거래일 조회·토큰 발급 중 네트워크 끊김 등
            log.warning("실행 중 KIS 호출 실패: %s", e)
            stopped = "network"
        if stopped in ("done", "errors") or not args.keep_going:
            break
        wait = km.seconds_until_blackout_end(now_kst(), settings) if stopped == "blackout" else 0.0
        wait = wait or settings.retry_wait_minutes * 60
        log.info("--keep-going: %s 로 멈춤, %.0f분 뒤 다시 시작", stopped, wait / 60)
        time.sleep(wait + 5)
    if stopped != "done":
        sys.exit(1)


def _run_once(args: argparse.Namespace, symbols: list[str], settings: km.MinuteBackfillSettings, kis: KisSettings,
              base: Path, log: logging.Logger) -> str:
    """백필 1회. 반환: 멈춘 이유 (done | blackout | rate_limit | network | errors)."""
    now = now_kst()
    if km.in_blackout(now, settings) and not args.ignore_blackout:
        return "blackout"
    end = args.end or km.last_complete_day(now, settings)
    start = args.start or now.date() - dt.timedelta(days=settings.lookback_days)
    empty_log = km.EmptyLog(base)

    with KisRestClient(kis, load_credentials()) as client:
        days = km.fetch_trading_days(client, settings.calendar_symbol, start, end)
        skip = set() if args.recheck_empty else empty_log.load()
        tasks = km.plan_backfill(symbols, days, base, skip, settings.calendar_symbol)
        total = len(tasks)
        if args.max_tasks is not None:
            tasks = tasks[:args.max_tasks]
        est_hours = len(tasks) * 4 / kis.requests_per_second / 3600
        log.info("종목 %d, 거래일 %d (%s~%s), 남은 종목·날짜 %d, 이번 실행 %d (예상 약 %.1f시간)",
                 len(symbols), len(days), days[0] if days else "-", days[-1] if days else "-",
                 total, len(tasks), est_hours)
        if args.dry_run or not tasks:
            return "done"
        if args.ignore_blackout:
            log.warning("blackout 무시: 장중에도 돌린다")
        res = km.run_backfill(client, tasks, base, settings, empty_log, ignore_blackout=args.ignore_blackout)
    log.info("끝: %s, 저장 %d, 빈 결과 %d, 오류 %d, 호출 %d", res.stopped, res.saved, res.empty, res.errors,
             res.calls)
    for sample in res.error_samples:
        log.info("  오류 예: %s", sample)
    return res.stopped


if __name__ == "__main__":
    main()
