"""학습 데이터 수집 진입점 (모듈 1). 시세는 .env QUOTE_SERVER 서버에서 조회 전용으로 받는다 (없으면 모의).

순서대로 한 번씩 돌린다 (매일 장 마감 후 다시 돌리면 그날 것까지 이어 받는다)
  conda run -n ai_dev python scripts/collect.py master      # 종목 마스터 → instruments
  conda run -n ai_dev python scripts/collect.py daily       # 일봉 백필 (KOSPI 주권 약 950종목 × 3호출 ≈ 50분)
  conda run -n ai_dev python scripts/collect.py index       # 지수 일봉 (KOSPI·KOSDAQ·KOSPI200, 지수당 약 8호출)
  conda run -n ai_dev python scripts/collect.py universe    # 월별 거래대금 상위 → 수집 대상(universe, context)
  conda run -n ai_dev python scripts/collect.py investor    # 수집 대상 종목 투자자 매매동향 (종목당 약 12호출)
  conda run -n ai_dev python scripts/collect.py minute      # 수집 대상 분봉 백필 (종목·날짜당 4호출)

매일 이어 받기 (cron 이 거래일 장 마감 뒤 부른다. 위 단계를 차례로 + 분봉은 --keep-going)
  conda run -n ai_dev python scripts/collect.py routine

확인·관리 (DB 만 읽고 쓴다. KIS 를 부르지 않는다)
  collect.py status
  collect.py targets list [--all]
  collect.py targets add 069500 --note "KODEX 200"      # source 기본 manual
  collect.py targets disable 069500 [--source manual]   # 지우지 않고 끈다
  collect.py catalog groups
  collect.py catalog search 삼성

KIS 로 확인만 (저장하지 않는다)
  collect.py catalog probe 069500 --day 2026-11-24
  collect.py catalog raw index_daily --code 0001 --start 2016-01-01 --end 2016-03-31   # 원 응답을 <데이터 루트>/probe/ 에

다른 PC 와 DB 주고받기 (KIS 를 부르지 않는다. docs/guides/wsl-home-backfill.md)
  collect.py export /mnt/c/mpp/mpp-home.sqlite3     # 지금 DB 의 사본 파일 하나를 만든다 (돌고 있어도 된다)
  collect.py merge ~/mpp-home.sqlite3 --dry-run     # 들어올 양만 센다
  collect.py merge ~/mpp-home.sqlite3               # 수집 원본(마스터·일봉·분봉·기록)을 이 DB 에 합친다

공통 규칙
- 같은 APP KEY 로 KIS 를 부르는 다른 프로세스(mppx 포함)와 동시에 돌리지 않는다
  KIS 를 부르는 명령은 <로그 폴더>/collect.lock 을 잡는다. 이미 잡혀 있으면 아무것도 하지 않고 끝난다
- minute 은 거래일 08:30~15:40 에 멈춘다. --keep-going 이면 스스로 다시 시작한다 (setsid nohup 으로 띄운다)
  --stop-on-blackout 을 더하면 장이 열릴 때 다시 기다리지 않고 끝낸다 (집 PC 주말 백필용)
- 로그: <데이터 루트>/logs/collect.log
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import json
import logging
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    # 패키지를 설치하지 않고 저장소 src/ 를 바로 import 한다
    sys.path.insert(0, str(SRC))

from mps.collect import catalog  # noqa: E402
from mps.collect.daily import daily_symbols, load_daily_settings, plan_daily, run_daily  # noqa: E402
from mps.collect.index import load_index_settings, plan_index, run_index  # noqa: E402
from mps.collect.investor import investor_end, load_investor_settings, plan_investor, run_investor  # noqa: E402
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
from mps.store.db import StoreError  # noqa: E402
from mps.store.merge import merge_collected, preview_merge  # noqa: E402
from mps.store.targets import SOURCES  # noqa: E402

log = logging.getLogger("collect")

# 종목코드 형식: 주식 6자리(영문 섞일 수 있음, 예: 0120G0), ETN 은 7자리(예: Q500067)
_SYMBOL_RE = re.compile(r"^[0-9A-Z]{6,9}$")

ClientFactory = Callable[[], KisRestClient]

# KIS 를 부르는 명령끼리 동시에 돌지 않게 잡는 잠금 파일 (로그 폴더 안)
LOCK_FILE_NAME = "collect.lock"
# 잠금을 잡는 명령 (--dry-run 은 KIS 를 부르지 않아 빼고, catalog 는 probe 만)
# merge 는 KIS 를 부르지 않지만 DB 에 수천만 행을 쓰므로, 수집과 겹쳐 서로 쓰기 대기로 실패하지 않게 같은 잠금을 잡는다
KIS_COMMANDS: frozenset[str] = frozenset({"master", "daily", "index", "investor", "minute", "routine", "merge"})


@contextlib.contextmanager
def kis_lock(logs_dir: Path) -> Iterator[bool]:
    """KIS 호출 잠금을 잡아 본다. 출력: 잡았으면 True, 다른 프로세스가 쥐고 있으면 False.

    cron 의 routine 과 사람이 띄운 minute --keep-going 이 같은 키로 겹쳐 부르면 호출 한도를 넘기므로 막는다.
    flock 은 프로세스가 죽으면 OS 가 풀어 주므로 남은 잠금 파일을 지울 필요가 없다.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / LOCK_FILE_NAME, "w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def needs_kis_lock(args: argparse.Namespace) -> bool:
    """이 명령이 KIS 를 부르는지 (잠금이 필요한지)."""
    if getattr(args, "dry_run", False):
        return False
    if args.command == "catalog":
        return args.action in ("probe", "raw")
    return args.command in KIS_COMMANDS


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
    pending = plan_daily(store, symbols, end, start)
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


def cmd_index(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    """지수 일봉 백필·이어 받기. 기간 끝은 일봉과 같이 데이터가 다 나온 마지막 날."""
    settings = load_index_settings()
    minute = load_minute_settings()
    now = now_kst()
    end = args.end or last_complete_day(now, minute.blackout_end)
    start = args.start or now.date() - dt.timedelta(days=settings.lookback_days)
    pending = plan_index(store, list(settings.codes), end)
    names = ", ".join(f"{code} {settings.codes[code]}" for code in pending)
    message = f"지수 일봉 {start}~{end}: 대상 {len(settings.codes)}개, 이번에 받을 {len(pending)}개 ({names or '-'})"
    print(message)
    log.info(message)
    if args.dry_run or not pending:
        return 0
    with make_client() as client:
        result = run_index(client, store, pending, start, end, minute.max_consecutive_errors)
    _report(result)
    return 0 if result.stopped == STOP_DONE else 1


def cmd_investor(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    """활성 수집 대상 종목의 투자자 매매동향 백필·이어 받기. 끝 날짜는 오늘을 뺀 마지막 거래일 (당일 값은 잠정치)."""
    settings = load_investor_settings()
    minute = load_minute_settings()
    now = now_kst()
    end = args.end or investor_end(now, minute.blackout_end)
    start = args.start or now.date() - dt.timedelta(days=settings.lookback_days)
    symbols = store.targets.active_symbols()
    if not symbols:
        print("수집 대상이 없습니다. collect.py universe 또는 targets add 를 먼저 실행하세요")
        return 1
    pending = plan_investor(store, symbols, end)
    if args.max_symbols is not None:
        pending = pending[:args.max_symbols]
    # 30거래일(약 42달력일)씩 받는다
    calls = len(pending) * ((end - start).days // 42 + 1)
    minutes = calls / load_quote_settings().requests_per_second / 60
    message = (f"투자자 매매동향 {start}~{end}: 대상 {len(symbols)}종목, 이번에 받을 {len(pending)}종목 "
               f"(호출 약 {calls}번, 약 {minutes:.0f}분) / {quote_server_line()}")
    print(message)
    log.info(message)
    if args.dry_run or not pending:
        return 0
    with make_client() as client:
        result = run_investor(client, store, pending, start, end, minute.max_consecutive_errors)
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
        # 집 PC 백필용: 장이 열리면 끝낸다. 기다렸다 15:40 에 다시 돌면 회사 PC 의 routine 과 같은 키로 겹친다
        if stopped == STOP_BLACKOUT and getattr(args, "stop_on_blackout", False):
            log.info("--stop-on-blackout: 장중(blackout)이라 끝냄")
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
    # now 를 넘기는 이유: 이 파일의 now_kst 하나로 시각을 정해 테스트에서 바꿔 끼울 수 있게 한다
    result = run_minute(client, store, tasks, settings, now=now_kst, ignore_blackout=args.ignore_blackout)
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


def cmd_routine(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    """매일 장 마감 뒤 이어 받기: master → daily → index → universe → investor → minute --keep-going. 출력: 종료 코드.

    기간은 각 단계 기본값(오늘 기준 lookback)이다. 이미 받은 것은 건너뛰므로 며칠 빠져도 다음 실행이 메운다.
    앞의 기간보다 오래된 데이터는 지우지 않는다 (1년 넘게 누적한다, 2026-12-09 결정).
    - master 실패: 이전 마스터로 계속한다 (신규 상장만 늦게 들어온다)
    - daily 실패: universe 를 건너뛴다 (반쪽 일봉으로 달 종목군을 고르면 안 된다). minute 은 기존 대상으로 돈다
    - index·investor 실패: 다음 단계는 그대로 돈다 (피처용 보조 데이터라 다음 날 routine 이 메운다)
    """
    failed: list[str] = []

    def step(name: str, run: Callable[[], int]) -> bool:
        log.info("routine: %s 시작", name)
        try:
            ok = run() == 0
        except Exception:  # noqa: BLE001 - 한 단계가 터져도 다음 단계는 돌린다
            log.exception("routine: %s 실패", name)
            ok = False
        if not ok:
            failed.append(name)
        return ok

    step("master", lambda: cmd_master(args, store, make_client))
    daily_args = argparse.Namespace(start=None, end=None, max_symbols=None, dry_run=False)
    daily_ok = step("daily", lambda: cmd_daily(daily_args, store, make_client))
    step("index", lambda: cmd_index(argparse.Namespace(start=None, end=None, dry_run=False), store, make_client))
    if daily_ok:
        step("universe", lambda: cmd_universe(argparse.Namespace(start=None, end=None), store, make_client))
    else:
        log.warning("routine: daily 가 끝나지 않아 universe 를 건너뜀")
    step("investor", lambda: cmd_investor(daily_args, store, make_client))
    minute_args = argparse.Namespace(start=None, end=None, max_tasks=None, dry_run=False, keep_going=True,
                                     ignore_blackout=False)
    step("minute", lambda: cmd_minute(minute_args, store, make_client))
    message = f"routine 끝: 실패 {', '.join(failed) if failed else '없음'}"
    print(message)
    log.info(message)
    return 1 if failed else 0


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
    for row in store.index_daily_bars.span():
        print(f"지수 일봉 {row['index_code']}: {row['count']}일 ({row['first']}~{row['last']})")
    investor = store.investor_daily.span()
    if investor["count"]:
        print(f"투자자 매매동향: {investor['symbols']}종목, {investor['count']}행 ({investor['first']}~{investor['last']})")
    for dataset in ("daily", "index_daily", "investor", "minute"):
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
    if args.action == "raw":
        return _catalog_raw(args, make_client)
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


def cmd_export(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    """지금 DB 를 사본 파일 하나로 만든다 (다른 PC 로 옮기기용). 이미 있는 파일에는 쓰지 않는다."""
    try:
        target = store.db.backup_to(args.file)
    except StoreError as e:
        print(f"내보내기 실패: {e}")
        return 1
    size_mb = target.stat().st_size / 1024 / 1024
    message = f"내보냄: {target} ({size_mb:,.0f}MB)"
    print(message)
    log.info(message)
    return 0


def cmd_merge(args: argparse.Namespace, store: Store, make_client: ClientFactory) -> int:
    """다른 PC 에서 가져온 DB 의 수집 원본을 이 DB 에 합친다. 원본 파일은 읽기만 한다."""
    try:
        preview = preview_merge(store, args.file)
        rows = ", ".join(f"{table} {count:,}" for table, count in preview.source_rows.items())
        days = f"{preview.minute_days[0]}~{preview.minute_days[1]}" if preview.minute_days else "없음"
        print(f"원본 {args.file}: {rows}")
        print(f"원본 분봉 기간: {days}, 이 DB 에 새로 들어올 분봉 종목·날짜(ok): {preview.new_minute_ok:,}")
        if args.dry_run:
            return 0
        counts = merge_collected(store, args.file)
    except StoreError as e:
        print(f"합치기 실패: {e}")
        return 1
    message = "합침: " + ", ".join(f"{table} {count:,}행" for table, count in counts.items())
    print(message)
    log.info(message)
    # 종목군·수집 대상은 합치지 않았다. 합친 일봉으로 다시 계산해야 대상이 맞는다
    print("다음: collect.py universe 로 종목군을 다시 계산하고 collect.py status 로 확인한다 (routine 도 universe 를 돈다)")
    return 0


def _catalog_raw(args: argparse.Namespace, make_client: ClientFactory) -> int:
    """새 시세 TR 원 응답을 한 번 받아 요약을 보이고 <데이터 루트>/probe/ 에 JSON 으로 남긴다 (DB 저장 안 함)."""
    end = args.end or last_complete_day(now_kst(), load_minute_settings().blackout_end)
    start = args.start or end - dt.timedelta(days=30)
    print(quote_server_line())
    with make_client() as client:
        result = catalog.raw_probe(client, args.kind, args.code, start, end)
    print(f"{result.kind} {result.tr_id} {result.params} (다음 페이지 표시 tr_cont={result.tr_cont!r})")
    print(f"  응답: rt_cd={result.body.get('rt_cd')} msg={result.body.get('msg1')}")
    for name, (rows, fields, first, last) in result.sections.items():
        span = f", 날짜 {first}~{last}" if first else ""
        print(f"  {name}: {rows}행{span}")
        print(f"    필드: {', '.join(fields)}")
    probe_dir = load_paths().data_root / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_kst().strftime("%Y%m%d-%H%M%S")
    target = probe_dir / f"{result.kind}-{result.params.get('FID_INPUT_ISCD', '')}-{stamp}.json"
    target.write_text(json.dumps({"kind": result.kind, "tr_id": result.tr_id, "params": result.params,
                                  "tr_cont": result.tr_cont, "body": result.body}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
    print(f"  원 응답: {target}")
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
    minute.add_argument("--stop-on-blackout", action="store_true",
                        help="--keep-going 이어도 장중(blackout)이 되면 기다리지 않고 끝낸다 (집 PC 백필용)")

    index = commands.add_parser("index", help="지수 일봉 백필 (kis.yaml index.codes)")
    index.add_argument("--start", type=date, help="시작 날짜 (기본: 오늘 - index.lookback_days)")
    index.add_argument("--end", type=date, help="끝 날짜 (기본: 일봉이 확정된 마지막 날)")
    index.add_argument("--dry-run", action="store_true", help="받을 양만 계산한다")

    investor = commands.add_parser("investor", help="수집 대상 종목 투자자 매매동향 백필")
    investor.add_argument("--start", type=date, help="시작 날짜 (기본: 오늘 - investor.lookback_days)")
    investor.add_argument("--end", type=date, help="끝 날짜 (기본: 오늘을 뺀 마지막 거래일, 당일 값은 잠정치)")
    investor.add_argument("--max-symbols", type=int, help="이번 실행에서 받을 종목 수 상한 (시험용)")
    investor.add_argument("--dry-run", action="store_true", help="받을 양만 계산한다")

    commands.add_parser("routine", help="매일 이어 받기: master → daily → index → universe → investor → minute")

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
    raw = catalog_actions.add_parser("raw", help="새 시세 TR(지수·투자자) 원 응답을 한 번 받아 본다 (DB 저장 안 함)")
    raw.add_argument("kind", choices=sorted(catalog.RAW_KINDS))
    raw.add_argument("--code", help="지수 업종코드(기본 0001 KOSPI) 또는 종목코드(기본 005930)")
    raw.add_argument("--start", type=date, help="기간 시작 (기본: 끝 - 30일, 기간을 받는 TR 만)")
    raw.add_argument("--end", type=date, help="기간 끝 (기본: 다 나온 마지막 날)")

    export = commands.add_parser("export", help="지금 DB 의 사본 파일을 만든다 (다른 PC 로 옮기기용)")
    export.add_argument("file", type=Path, help="만들 파일 (이미 있으면 쓰지 않는다)")

    merge = commands.add_parser("merge", help="다른 PC 에서 가져온 DB 의 수집 원본을 이 DB 에 합친다")
    merge.add_argument("file", type=Path, help="합칠 DB 파일 (읽기만 한다)")
    merge.add_argument("--dry-run", action="store_true", help="들어올 양만 센다")
    return parser


COMMANDS = {"master": cmd_master, "daily": cmd_daily, "index": cmd_index, "investor": cmd_investor,
            "universe": cmd_universe, "minute": cmd_minute,
            "routine": cmd_routine, "status": cmd_status, "targets": cmd_targets, "catalog": cmd_catalog,
            "export": cmd_export, "merge": cmd_merge}


def main(argv: Sequence[str] | None = None, make_client: ClientFactory = default_client) -> int:
    """명령 실행. make_client 는 테스트에서 가짜 KIS 클라이언트로 바꿔 끼운다. 출력: 종료 코드."""
    args = build_parser().parse_args(argv)
    paths = load_paths()
    setup_logging("collect", paths.logs_dir)
    # httpx 는 요청마다 INFO 로그를 남겨 너무 길어진다
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if not needs_kis_lock(args):
        with open_store() as store:
            return COMMANDS[args.command](args, store, make_client)
    with kis_lock(paths.logs_dir) as locked:
        if not locked:
            message = f"다른 수집이 KIS 를 쓰고 있어 {args.command} 를 건너뜀 ({paths.logs_dir / LOCK_FILE_NAME})"
            print(message)
            log.info(message)
            # cron 의 routine 이 겹친 것은 정상이라 0, 사람이 부른 명령은 못 돌았으니 1
            return 0 if args.command == "routine" else 1
        with open_store() as store:
            return COMMANDS[args.command](args, store, make_client)


if __name__ == "__main__":
    sys.exit(main())
