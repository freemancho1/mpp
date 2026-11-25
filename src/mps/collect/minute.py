"""수집 4단계: 활성 수집 대상의 1분봉 백필 → minute_bars 테이블.

- 대상: collect_targets 의 활성 종목 합집합 (universe + context + manual)
- 날짜: 기준 종목(calendar_symbol, 005930) 일봉이 있는 날 = 거래일. 오늘 - lookback_days ~ 다 나온 마지막 날
- 순서: 가장 오래된 날짜부터. KIS 분봉 조회 범위(약 1년)는 매일 하루씩 줄어 오래된 날이 먼저 사라지기 때문이다
  같은 날짜 안에서는 기준 종목을 맨 앞에, 이어서 대상 순서 (맥락 → 직접 추가 → 종목군)
- 기준 종목 분봉이 빈 날은 조회 범위 밖으로 보고 그날 다른 종목은 묻지 않는다 (범위 밖 날짜에 호출을 버리지 않게)
- 종목·날짜 하루치를 다 받은 뒤 분봉 저장 + collect_log 기록을 한 트랜잭션으로 한다
  → 끊겨도 반쪽짜리 하루가 남지 않고, 다시 실행하면 빠진 것부터 이어 받는다
- 거래일 장중(blackout, 기본 08:30~15:40)에는 멈춘다. 같은 APP KEY 의 호출 한도를 매매 엔진에 남기기 위해서다
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mps.collect.quotes import QuoteFormatError, fetch_daily, fetch_minute_day
from mps.collect.runtime import (
    STOP_BLACKOUT,
    STOP_ERRORS,
    STOP_NETWORK,
    STOP_RATE_LIMIT,
    CollectResult,
    in_blackout,
)
from mps.common.config import ConfigError, parse_hhmm, read_config
from mps.common.timeutil import now_kst
from mps.kis.rest import KisApiError, KisRateLimitError, KisRestClient
from mps.store import Store

log = logging.getLogger(__name__)

DATASET: str = "minute"


@dataclass(frozen=True)
class MinuteSettings:
    """config/kis.yaml minute. 시각은 KST 벽시계 time."""

    session_start: dt.time        # 받을 첫 봉 시각 (09:00)
    session_end: dt.time          # 받을 마지막 봉 시각 (15:30 종가 단일가 봉)
    blackout_start: dt.time       # 장중 백필 금지 시작 (08:30)
    blackout_end: dt.time         # 장중 백필 금지 끝 (15:40). 이 시각 이후 그날 분봉이 다 나왔다고 본다
    lookback_days: int            # 오늘부터 며칠 전(달력)까지 시도할지
    calendar_symbol: str          # 거래일·조회 범위 판정용 기준 종목
    max_consecutive_errors: int   # 종목 오류가 연속 이만큼이면 멈춘다
    retry_wait_minutes: float     # --keep-going 재시도 대기 (분)


def load_minute_settings(config_dir: Path | None = None) -> MinuteSettings:
    """kis.yaml minute 을 읽는다. 검증: 시작 < 끝, 양수, 기준 종목 6자리."""
    data = read_config("kis.yaml", config_dir)
    try:
        section = data["minute"]
        settings = MinuteSettings(
            session_start=parse_hhmm(section["session_start"], "session_start"),
            session_end=parse_hhmm(section["session_end"], "session_end"),
            blackout_start=parse_hhmm(section["blackout_start"], "blackout_start"),
            blackout_end=parse_hhmm(section["blackout_end"], "blackout_end"),
            lookback_days=int(section["lookback_days"]),
            calendar_symbol=str(section["calendar_symbol"]),
            max_consecutive_errors=int(section["max_consecutive_errors"]),
            retry_wait_minutes=float(section["retry_wait_minutes"]),
        )
    except (KeyError, TypeError) as e:
        raise ConfigError(f"kis.yaml minute 에 필수 항목이 없습니다: {e}") from e
    if not settings.session_start < settings.session_end or not settings.blackout_start < settings.blackout_end:
        raise ConfigError("minute 시각은 시작 < 끝 이어야 합니다")
    if min(settings.lookback_days, settings.max_consecutive_errors, settings.retry_wait_minutes) <= 0:
        raise ConfigError("minute.lookback_days, max_consecutive_errors, retry_wait_minutes 는 양수여야 합니다")
    if not (len(settings.calendar_symbol) == 6 and settings.calendar_symbol.isdigit()):
        raise ConfigError(f"calendar_symbol 은 6자리 종목코드여야 합니다: {settings.calendar_symbol!r}")
    return settings


def trading_days(client: KisRestClient | None, store: Store, calendar_symbol: str,
                 start: dt.date, end: dt.date) -> list[dt.date]:
    """start~end 의 거래일 (기준 종목 일봉이 있는 날).

    DB 의 기준 종목 일봉이 end 까지 없으면 KIS 에서 그 기간 일봉을 받아 저장한 뒤 다시 읽는다 (호출 약 3번).
    client 가 None 이면(--dry-run) KIS 를 부르지 않고 DB 에 있는 것만 쓴다.
    """
    days = store.daily_bars.trading_days(calendar_symbol, start, end)
    if client is not None and (not days or days[-1] < end):
        frame = fetch_daily(client, calendar_symbol, start, end, adjusted=True)
        store.daily_bars.upsert_frame(frame, adjusted=True)
        days = store.daily_bars.trading_days(calendar_symbol, start, end)
    return days


def plan_minute(store: Store, symbols: Sequence[str], days: Sequence[dt.date],
                calendar_symbol: str) -> list[tuple[dt.date, str]]:
    """받을 (날짜, 종목) 목록.

    - 오래된 날짜부터, 날짜 안에서는 기준 종목 → symbols 순서 (중복 제거)
    - collect_log 에 ok/empty 로 남은 것은 뺀다 (error 는 다시 시도한다)
    - 기준 종목이 empty 로 남은 날짜는 통째로 뺀다 (조회 범위 밖)
    """
    done = store.collect_log.keys(DATASET, ["ok", "empty"])
    empty = store.collect_log.keys(DATASET, ["empty"])
    out_of_range = {day for symbol, day in empty if symbol == calendar_symbol}
    ordered = list(dict.fromkeys([calendar_symbol, *symbols]))
    tasks: list[tuple[dt.date, str]] = []
    for day in sorted(days):
        if day in out_of_range:
            continue
        tasks.extend((day, symbol) for symbol in ordered if (symbol, day) not in done)
    return tasks


def run_minute(client: KisRestClient, store: Store, tasks: Sequence[tuple[dt.date, str]], settings: MinuteSettings,
               now: Callable[[], dt.datetime] = now_kst, ignore_blackout: bool = False, progress_every: int = 50,
               on_progress: Callable[[str], None] | None = None) -> CollectResult:
    """tasks 를 차례로 받아 저장한다.

    멈추는 경우: blackout 진입, 호출 한도 초과 지속, 네트워크 끊김, 종목 오류 연속 max_consecutive_errors 회
    출력: CollectResult (saved = 저장한 종목·날짜 수)
    """
    result = CollectResult()
    calls_before = client.calls
    consecutive_errors = 0
    # 이번 실행 중 기준 종목이 비어 조회 범위 밖으로 판정된 날
    out_of_range: set[dt.date] = set()
    for index, (day, symbol) in enumerate(tasks, start=1):
        if day in out_of_range:
            continue
        if not ignore_blackout and in_blackout(now(), settings.blackout_start, settings.blackout_end):
            result.stopped = STOP_BLACKOUT
            break
        try:
            frame = fetch_minute_day(client, symbol, day, settings.session_start, settings.session_end)
        except KisRateLimitError:
            result.stopped = STOP_RATE_LIMIT
            break
        except (KisApiError, QuoteFormatError) as e:
            if isinstance(e, KisApiError) and e.code == "network":
                result.stopped = STOP_NETWORK
                break
            # 그 밖의 오류는 이 종목·날짜만 error 로 남기고 넘어간다. 다음 실행에서 다시 시도한다
            result.add_error(f"{symbol} {day}: {e}")
            store.collect_log.record(DATASET, symbol, day, "error", message=str(e))
            consecutive_errors += 1
            log.warning("분봉 %s %s 실패: %s", symbol, day, e)
            if consecutive_errors >= settings.max_consecutive_errors:
                result.stopped = STOP_ERRORS
                break
            continue
        consecutive_errors = 0
        # 분봉과 기록을 한 트랜잭션으로 저장한다 (기록만 있고 분봉이 없는 상태가 생기지 않게)
        with store.db.transaction():
            store.minute_bars.upsert_frame(frame)
            store.collect_log.record(DATASET, symbol, day, "ok" if len(frame) else "empty", rows=len(frame))
        if len(frame):
            result.saved += 1
        else:
            result.empty += 1
            if symbol == settings.calendar_symbol:
                out_of_range.add(day)
                log.info("%s: 기준 종목 분봉이 없어 조회 범위 밖으로 보고 건너뜁니다", day)
        if progress_every and index % progress_every == 0:
            message = (f"분봉 진행 {index}/{len(tasks)} ({day} {symbol}), 저장 {result.saved}, "
                       f"빈 결과 {result.empty}, 오류 {result.errors}, 호출 {client.calls - calls_before}")
            log.info(message)
            if on_progress:
                on_progress(message)
    result.calls = client.calls - calls_before
    return result
