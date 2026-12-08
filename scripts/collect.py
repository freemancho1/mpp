"""학습 데이터 수집 진입점 (모듈 1). 시세는 .env QUOTE_SERVER 서버에서 조회 전용으로 받는다 (없으면 모의).

순서대로 한 번씩 돌린다 (매일 장 마감 후 다시 돌리면 그날 것까지 이어 받는다)
  conda run -n ai_dev python scripts/collect.py master      # 종목 마스터 → instruments
  conda run -n ai_dev python scripts/collect.py daily       # 일봉 백필 (KOSPI 주권 약 950종목 × 3호출 ≈ 50분)
  conda run -n ai_dev python scripts/collect.py universe    # 월별 거래대금 상위 → 수집 대상(universe, context)
  conda run -n ai_dev python scripts/collect.py minute      # 수집 대상 분봉 백필 (종목·날짜당 4호출)

확인·관리 (DB 만 읽고 쓴다. KIS 를 부르지 않는다)
  collect.py status
  collect.py targets list [--all]
  collect.py targets add 069500 --note "KODEX 200"      # source 기본 manual
  collect.py targets disable 069500 [--source manual]   # 지우지 않고 끈다
  collect.py catalog groups
  collect.py catalog search 삼성

KIS 로 확인만 (저장하지 않는다)
  collect.py catalog probe 069500 --day 2026-11-24

공통 규칙
- 같은 APP KEY 로 KIS 를 부르는 다른 프로세스(mppx 포함)와 동시에 돌리지 않는다
- minute 은 거래일 08:30~15:40 에 멈춘다. --keep-going 이면 스스로 다시 시작한다 (setsid nohup 으로 띄운다)
- 로그: <데이터 루트>/logs/collect.log
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    # 패키지를 설치하지 않고 저장소 src/ 를 바로 import 한다
    sys.path.insert(0, str(SRC))

from mps.collect import catalog  # noqa: E402
from mps.collect.daily import daily_symbols, load_daily_settings, plan_daily, run_daily  # noqa: E402
from mps.collect.master import collect_master  # noqa: E402
from mps.collect.quotes import quote_client  # noqa: E402
from mps.collect.minute import (  # noqa: E402
    MinuteSettings,
    load_minute_settings,
    plan_minute,
    run_minute,
    trading_days,
)
from mps.collect.runtime import (  # noqa: E402
    RETRYABLE_STOPS,
    STOP_BLACKOUT,
    STOP_DONE,
    STOP_NETWORK,
    in_blackout,
    last_complete_day,
    seconds_until,
)
from mps.collect.universe import build_universe, load_universe_settings  # noqa: E402
from mps.common.config import load_paths  # noqa: E402
from mps.common.log import setup_logging  # noqa: E402
from mps.common.timeutil import now_kst  # noqa: E402
from mps.kis.master import load_master_sources  # noqa: E402
from mps.kis.rest import KisApiError, KisRestClient, load_quote_settings  # noqa: E402
from mps.store import Store, open_store  # noqa: E402
from mps.store.targets import SOURCES  # noqa: E402

log = logging.getLogger("collect")

# 종목코드 형식: 주식 6자리(영문 섞일 수 있음, 예: 0120G0), ETN 은 7자리(예: Q500067)
_SYMBOL_RE = re.compile(r"^[0-9A-Z]{6,9}$")

ClientFactory = Callable[[], KisRestClient]


def require_calls_enabled() -> None:
    """이 저장소가 수집(외부 호출)을 해도 되는지 확인한다. 꺼져 있으면 안내를 띄우고 멈춘다.

    kis.yaml calls_enabled 는 APP KEY 를 쓰는 저장소 하나만 true 다 (2026-11-25: mppx).
    마스터 다운로드는 APP KEY 를 쓰지 않지만, "꺼진 저장소는 아무것도 수집하지 않는다"로 규칙을 단순하게 둔다.
    """
    if not load_quote_settings().calls_enabled:
        sys.exit("이 저장소는 KIS 호출이 꺼져 있습니다 (config/kis.yaml calls_enabled: false). "
                 "지금은 mppx 에서 수집한다")


def default_client() -> KisRestClient:
    """.env QUOTE_SERVER 서버의 시세 조회 전용 클라이언트를 만든다. 호출이 꺼져 있으면 멈춘다.

    2026-12-08 결정: 시세는 실서버에서 받아도 되지만 조회 전용으로만 연다 (CLAUDE.md 8절).
    """
    require_calls_enabled()
    client = quote_client()
    # 수집은 시세 조회만 한다. 조회 전용이 아닌 클라이언트로는 어느 서버든 돌리지 않는다
    if not client.read_only:
        client.close()
        sys.exit("수집은 조회 전용 KIS 클라이언트로만 돌린다")
    return client


def quote_server_line() -> str:
    """지금 설정의 시세 서버 한 줄 (설정만 읽고 KIS 는 부르지 않는다). 예: 시세 서버: live (조회 전용, 초당 5회)."""
    settings = load_quote_settings()
    return f"시세 서버: {settings.mode} (조회 전용, 초당 {settings.requests_per_second:g}회)"


# ----- KIS 를 부르는 단계 -----

def cmd_master(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    if make_client is default_client:
        require_calls_enabled()
    counts =collect_master(store, load_master_sources(), now_kst().date())
    for market, count in counts.items():
        print(f"{market}: {count}종목 저장")
    print("다음: collect.py catalog groups 로 종류를 보거나, collect.py daily 로 일봉을 받는다")
    return 0


def cmd_daily(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    settings = load_daily_settings()
    minute = load_minute_settings()
    now = now_kst()
    # 끝 날짜: 그날 장이 끝나 일봉이 확정된 마지막 날 (분봉과 같은 기준 시각을 쓴다)
    end = args.end or last_complete_day(now, minute.blackout_end)
    start = args.start or now.date() - dt.timedelta(days=settings.lookback_days)
    symbols = daily_symbols(store, settings.groups)
    if not symbols:
        print("일봉 받을 종목이 없습니다. collect.py master 를 먼저 실행하세요")
        return 1
    pending = plan_daily(store, symbols, end)
    if args.max_symbols is not None:
        pending = pending[:args.max_symbols]
    # 1년치 ≈ 종목당 3호출 (100일씩)
    calls = len(pending) * ((end - start).days // 140 + 1)
    server = quote_server_line()
    minutes = calls / load_quote_settings().requests_per_second / 60
    message = (f"일봉 {start}~{end}: 대상 {len(symbols)}종목, 이번에 받을 {len(pending)}종목 "
               f"(호출 약 {calls}번, 약 {minutes:.0f}분) / {server}")
    print(message)
    log.info(message)
    if args.dry_run or not pending:
        return 0
    with make_client() as client:
        result = run_daily(client, store, pending, start, end, settings, minute.max_consecutive_errors)
    _report(result)
    return 0 if result.stopped == STOP_DONE else 1


def cmd_minute(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    settings = load_minute_settings()
    # --keep-going 이면 멈출 때마다 기다렸다가 계획을 다시 세워 이어 받는다
    while True:
        try:
            stopped = _minute_once(args, store, make_client, settings)
        except KisApiError as e:
            # 거래일 조회·토큰 발급 중 네트워크가 끊긴 경우 등
            log.warning("분봉 실행 중 KIS 호출 실패: %s", e)
            stopped = STOP_NETWORK
        if stopped not in RETRYABLE_STOPS or not args.keep_going:
            break
        # 장중이면 끝날 때까지, 네트워크·호출 한도면 정해진 시간만큼 기다린다
        wait = seconds_until(now_kst(), settings.blackout_end) if stopped == STOP_BLACKOUT else 0.0
        wait = wait or settings.retry_wait_minutes * 60
        log.info("--keep-going: %s 로 멈춤, %.0f분 뒤 다시 시작", stopped, wait / 60)
        time.sleep(wait + 5)
    return 0 if stopped == STOP_DONE else 1


def _minute_once(args: argparse.Namespace, store: Store, make_client: ClientFactory,
                 settings: MinuteSettings) -> str:
    """분봉 백필 1회. 출력: 멈춘 이유."""
    now = now_kst()
    if not args.ignore_blackout and not args.dry_run and in_blackout(now, settings.blackout_start,
                                                                       settings.blackout_end):
        log.info("장중(blackout)이라 받지 않습니다")
        return STOP_BLACKOUT
    end = args.end or last_complete_day(now, settings.blackout_end)
    start = args.start or now.date() - dt.timedelta(days=settings.lookback_days)
    symbols = store.targets.active_symbols()
    if not symbols:
        print("수집 대상이 없습니다. collect.py universe 또는 targets add 를 먼저 실행하세요")
        return STOP_DONE
    if args.dry_run:
        # KIS 를 부르지 않고 DB 의 기준 종목 일봉으로만 계산한다
        return _minute_plan(args, store, None, settings, symbols, start, end)
    with make_client() as client:
        return _minute_plan(args, store, client, settings, symbols, start, end)


def _minute_plan(args: argparse.Namespace, store: Store, client: KisRestClient | None, settings: MinuteSettings,
                 symbols: list[str], start: dt.date, end: dt.date) -> str:
    days = trading_days(client, store, settings.calendar_symbol, start, end)
    tasks = plan_minute(store, symbols, days, settings.calendar_symbol)
    total = len(tasks)
    if args.max_tasks is not None:
        tasks = tasks[:args.max_tasks]
    rps = load_quote_settings().requests_per_second
    hours = len(tasks) * 4 / rps / 3600   # 종목·날짜당 약 4호출
    message = (f"분봉: 대상 {len(symbols)}종목, 거래일 {len(days)} ({days[0] if days else '-'}~"
               f"{days[-1] if days else '-'}), 남은 종목·날짜 {total}, 이번 실행 {len(tasks)} (약 {hours:.1f}시간)"
               f" / {quote_server_line()}")
    print(message)
    log.info(message)
    if client is None or not tasks:
        return STOP_DONE
    result = run_minute(client, store, tasks, settings, ignore_blackout=args.ignore_blackout)
    _report(result)
    return result.stopped


def cmd_universe(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    settings = load_universe_settings()
    minute = load_minute_settings()
    today = now_kst().date()
    # 기본 기간: 분봉 백필 기간과 같게 (그 기간 각 달의 종목군 분봉을 받는다)
    start = args.start or today - dt.timedelta(days=minute.lookback_days)
    end = args.end or today
    result = build_universe(store, settings, start, end)
    print(f"종목군 {start}~{end}: {result['months']}개월, 합집합 {result['union']}종목, "
          f"대상에서 꺼진 종목 {result['disabled']}")
    print(f"활성 수집 대상: {len(store.targets.active_symbols())}종목 (다음: collect.py minute)")
    return 0


# ----- DB 만 쓰는 명령 -----

def cmd_status(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    print(f"DB: {store.db.path} (스키마 {store.db.schema_version})")
    print(f"종목 마스터: {store.instruments.count()}종목")
    for row in store.targets.summary():
        print(f"수집 대상 {row['source']}: 켜짐 {row['enabled']}, 꺼짐 {row['disabled']}")
    print(f"활성 수집 대상 합집합: {len(store.targets.active_symbols())}종목")
    months = store.universe.months()
    print(f"월별 종목군: {len(months)}개월" + (f" ({months[0]}~{months[-1]})" if months else ""))
    print(f"일봉: {store.daily_bars.count()}행")
    for dataset in ("daily", "minute"):
        counts = ", ".join(f"{row['status']} {row['count']}" for row in store.collect_log.summary(dataset))
        print(f"수집 기록 {dataset}: {counts or '없음'}")
    day_counts = store.minute_bars.day_counts()
    if day_counts:
        print(f"분봉: {len(day_counts)}일 ({day_counts[0][0]}~{day_counts[-1][0]}), "
              f"최근 5일 종목 수: " + ", ".join(f"{day} {count}" for day, count in day_counts[-5:]))
    else:
        print("분봉: 없음")
    for row in store.collect_log.recent_errors("minute", limit=5):
        print(f"  최근 분봉 오류: {row['symbol']} {row['date']} {row['message'][:80]}")
    return 0


def cmd_targets(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    targets = store.targets
    if args.action == "list":
        rows = targets.list(None if args.all else {"enabled": 1}, order_by=["source", "symbol"])
        for row in rows:
            instrument = store.instruments.get(symbol=row["symbol"]) or {}
            state = "" if row["enabled"] else " (꺼짐)"
            print(f"{row['source']:8} {row['symbol']:9} {instrument.get('name', '?')}{state} {row['note']}")
        print(f"{len(rows)}건")
        return 0
    bad = [symbol for symbol in args.symbols if not _SYMBOL_RE.match(symbol)]
    if bad:
        print(f"종목코드 형식이 잘못되었습니다: {bad}")
        return 1
    for symbol in args.symbols:
        if args.action == "add":
            if store.instruments.get(symbol=symbol) is None:
                print(f"주의: {symbol} 은 종목 마스터에 없습니다 (probe 로 데이터가 나오는지 확인하세요)")
            targets.add(symbol, args.source, args.note)
            print(f"추가: {symbol} ({args.source})")
        elif args.action in ("enable", "disable"):
            changed = targets.set_enabled(symbol, args.source, args.action == "enable")
            print(f"{'켬' if args.action == 'enable' else '끔'}: {symbol} ({args.source})" if changed
                  else f"없음: {symbol} ({args.source})")
        elif args.action == "remove":
            # 대상 행만 지운다. 이미 받은 분봉·일봉은 그대로 남는다
            removed = targets.delete(symbol=symbol, source=args.source)
            print(f"삭제: {symbol} ({args.source})" if removed else f"없음: {symbol} ({args.source})")
    return 0


def cmd_catalog(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    if args.action == "groups":
        rows = catalog.group_rows(store)
        if not rows:
            print("종목 마스터가 없습니다. collect.py master 를 먼저 실행하세요")
            return 1
        for row in rows:
            print(f"{row['market']} {row['group_code']} {row['group_name']}: {row['total']}종목 "
                  f"(우선주 {row['preferred']}, KOSPI200 {row['kospi200']}, 스팩 {row['spac']}, "
                  f"관리 {row['managed']}, 정지 {row['halted']})")
        return 0
    if args.action == "search":
        rows = catalog.search_rows(store, args.text, args.limit)
        for row in rows:
            target = f" [대상: {row['target_sources']}]" if row["target_sources"] else ""
            print(f"{row['symbol']:9} {row['name']} {row['group_code']}({row['group_name']}) "
                  f"시총 {row['market_cap']}억{target}")
        print(f"{len(rows)}건")
        return 0
    # probe: KIS 로 확인만 한다
    if not _SYMBOL_RE.match(args.symbol):
        print(f"종목코드 형식이 잘못되었습니다: {args.symbol}")
        return 1
    day = args.day or last_complete_day(now_kst(), load_minute_settings().blackout_end)
    print(quote_server_line())
    with make_client() as client:
        result = catalog.probe(client, store, args.symbol, day, load_minute_settings())
    name = result.instrument.get("name", "마스터에 없음")
    print(f"{result.symbol} {name}")
    print(f"  일봉: {day} 이전 30일 중 {result.daily_rows}일 (마지막 {result.daily_last})")
    print(f"  분봉 {day}: {result.minute_rows}개 ({result.minute_first}~{result.minute_last}), "
          f"거래량 {result.minute_volume:,}주")
    if result.minute_rows:
        print(f"  대상에 넣으려면: collect.py targets add {result.symbol} --note \"...\"")
    return 0


def _report(result) -> None:  # noqa: ANN001
    message = (f"끝: {result.stopped}, 저장 {result.saved}, 빈 결과 {result.empty}, 오류 {result.errors}, "
               f"호출 {result.calls}")
    print(message)
    log.info(message)
    for sample in result.error_samples:
        log.info("  오류 예: %s", sample)


# ----- 인자 -----

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    date = dt.date.fromisoformat

    commands.add_parser("master", help="KIS 종목 마스터 → instruments")

    daily = commands.add_parser("daily", help="일봉 백필")
    daily.add_argument("--start", type=date, help="시작 날짜 (기본: 오늘 - daily.lookback_days)")
    daily.add_argument("--end", type=date, help="끝 날짜 (기본: 일봉이 확정된 마지막 날)")
    daily.add_argument("--max-symbols", type=int, help="이번 실행에서 받을 종목 수 상한 (시험용)")
    daily.add_argument("--dry-run", action="store_true", help="받을 양만 계산한다")

    universe = commands.add_parser("universe", help="월별 거래대금 상위 종목군 → 수집 대상")
    universe.add_argument("--start", type=date, help="시작 날짜 (기본: 오늘 - minute.lookback_days)")
    universe.add_argument("--end", type=date, help="끝 날짜 (기본: 오늘)")

    minute = commands.add_parser("minute", help="수집 대상 분봉 백필")
    minute.add_argument("--start", type=date, help="시작 날짜 (기본: 오늘 - minute.lookback_days)")
    minute.add_argument("--end", type=date, help="끝 날짜 (기본: 분봉이 다 나온 마지막 날)")
    minute.add_argument("--max-tasks", type=int, help="이번 실행에서 받을 종목·날짜 수 상한 (시험용)")
    minute.add_argument("--dry-run", action="store_true", help="KIS 를 부르지 않고 받을 양만 계산한다")
    minute.add_argument("--keep-going", action="store_true", help="멈춰도 기다렸다가 스스로 다시 시작한다")
    minute.add_argument("--ignore-blackout", action="store_true",
                        help="장중에도 돌린다 (같은 키를 쓰는 매매 엔진이 없을 때만)")

    commands.add_parser("status", help="수집 현황 (DB 만 읽음)")

    targets = commands.add_parser("targets", help="수집 대상 관리 (DB 만 씀)")
    target_actions = targets.add_subparsers(dest="action", required=True)
    target_list = target_actions.add_parser("list", help="대상 목록")
    target_list.add_argument("--all", action="store_true", help="꺼진 대상도 보인다")
    for action, help_text in (("add", "대상 추가 (있으면 다시 켬)"), ("enable", "켬"), ("disable", "끔 (지우지 않음)"),
                              ("remove", "대상 행 삭제 (받은 데이터는 남음)")):
        sub = target_actions.add_parser(action, help=help_text)
        sub.add_argument("symbols", nargs="+", help="종목코드")
        sub.add_argument("--source", choices=SOURCES, default="manual", help="출처 (기본 manual)")
        if action == "add":
            sub.add_argument("--note", default="", help="메모 (왜 넣었는지)")

    catalog_parser = commands.add_parser("catalog", help="수집 대상 탐색")
    catalog_actions = catalog_parser.add_subparsers(dest="action", required=True)
    catalog_actions.add_parser("groups", help="증권 그룹별 종목 수 (DB 만 읽음)")
    search = catalog_actions.add_parser("search", help="종목명·코드 검색 (DB 만 읽음)")
    search.add_argument("text")
    search.add_argument("--limit", type=int, default=30)
    probe = catalog_actions.add_parser("probe", help="KIS 일봉·분봉이 나오는지 확인 (저장 안 함)")
    probe.add_argument("symbol")
    probe.add_argument("--day", type=date, help="분봉을 확인할 날짜 (기본: 다 나온 마지막 날)")
    return parser


COMMANDS = {"master": cmd_master, "daily": cmd_daily, "universe": cmd_universe, "minute": cmd_minute,
            "status": cmd_status, "targets": cmd_targets, "catalog": cmd_catalog}


def main(argv: Sequence[str] | None = None, make_client: ClientFactory = default_client) -> int:
    """명령 실행. make_client 는 테스트에서 가짜 KIS 클라이언트로 바꿔 끼운다. 출력: 종료 코드."""
    args = build_parser().parse_args(argv)
    paths = load_paths()
    setup_logging("collect", paths.logs_dir)
    # httpx 는 요청마다 INFO 로그를 남겨 너무 길어진다
    logging.getLogger("httpx").setLevel(logging.WARNING)
    with open_store() as store:
        return COMMANDS[args.command](args, store, make_client)


if __name__ == "__main__":
    sys.exit(main())
