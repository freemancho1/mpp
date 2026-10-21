"""KIS REST 1분봉 백필.

- 일별 분봉 조회(FHKST03010230)로 종목·날짜 하루치를 받아 raw/minute/<날짜>/part-NNNNN.parquet 에 저장한다
  part 하나에 여러 종목(batch_symbols 개)을 묶는다. 종목 수만큼 작은 파일이 생기지 않게 하려는 것이다
- 종목마다 하루치를 다 받은 뒤에만 묶음에 넣는다. part 에 들어 있는 종목·날짜는 완료된 것이다
- 끊기면 아직 저장하지 않은 묶음(최대 batch_symbols 종목)만 다시 받는다
- 데이터가 없는 종목·날짜(상장 전, 거래정지, 조회 범위 밖)는 빈 결과 기록(_empty.csv)에 추가해 다시 묻지 않는다
- 순서는 가장 오래된 날짜부터, 같은 날짜 안에서는 기준 종목(calendar_symbol)을 맨 앞에 두고 주어진 종목 순서다
- 기준 종목 분봉이 빈 날짜는 조회 범위 밖으로 보고 그날 다른 종목은 묻지 않는다 (범위 밖 날짜에 낭비하는 호출을 막는다)
- 끊기면 다시 실행해 빠진 것부터 이어 받는다
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from mps.collect import storage
from mps.collect.kis_rest import KisApiError, KisRateLimitError, KisRestClient
from mps.collect.schema import MINUTE_COLUMNS, validate_minutes
from mps.common.config import ConfigError, parse_hhmm, read_config
from mps.common.timeutil import kst, now_kst, to_epoch_ns, to_kst

log = logging.getLogger(__name__)

MINUTE_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
MINUTE_TR_ID: str = "FHKST03010230"
DAILY_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
DAILY_TR_ID: str = "FHKST03010100"

# KIS 응답 한 번의 최대 행 수 (API 고정값)
MINUTE_PAGE_SIZE: int = 120
DAILY_PAGE_SIZE: int = 100
# 하루치 분봉 조회 페이지 수 상한 (정규장 381개 봉 = 4페이지. 응답 이상으로 끝없이 도는 것을 막는다)
_MAX_PAGES_PER_DAY: int = 12

EMPTY_LOG_NAME: str = "_empty.csv"


@dataclass(frozen=True)
class MinuteBackfillSettings:
    """config/kis.yaml minute_backfill. 시각은 KST 벽시계 time."""

    session_start: dt.time
    session_end: dt.time
    blackout_start: dt.time
    blackout_end: dt.time
    lookback_days: int
    calendar_symbol: str
    max_consecutive_errors: int
    batch_symbols: int
    retry_wait_minutes: float


def load_backfill_settings(config_dir: Path | None = None) -> MinuteBackfillSettings:
    """kis.yaml 의 minute_backfill 을 읽는다. 검증: 시작 < 끝, lookback·오류 한도 양수, 기준 종목 6자리."""
    data = read_config("kis.yaml", config_dir)
    try:
        m = data["minute_backfill"]
        s = MinuteBackfillSettings(
            session_start=parse_hhmm(m["session_start"], "session_start"),
            session_end=parse_hhmm(m["session_end"], "session_end"),
            blackout_start=parse_hhmm(m["blackout_start"], "blackout_start"),
            blackout_end=parse_hhmm(m["blackout_end"], "blackout_end"),
            lookback_days=int(m["lookback_days"]),
            calendar_symbol=str(m["calendar_symbol"]),
            max_consecutive_errors=int(m["max_consecutive_errors"]),
            batch_symbols=int(m["batch_symbols"]),
            retry_wait_minutes=float(m["retry_wait_minutes"]),
        )
    except KeyError as e:
        raise ConfigError(f"kis.yaml minute_backfill 에 필수 항목이 없습니다: {e}") from e
    if not s.session_start < s.session_end or not s.blackout_start < s.blackout_end:
        raise ConfigError("minute_backfill 시각은 시작 < 끝 이어야 합니다")
    if s.lookback_days <= 0 or s.max_consecutive_errors <= 0 or s.batch_symbols <= 0 or s.retry_wait_minutes <= 0:
        raise ConfigError("lookback_days, max_consecutive_errors, batch_symbols 는 양수여야 합니다")
    if not (len(s.calendar_symbol) == 6 and s.calendar_symbol.isdigit()):
        raise ConfigError(f"calendar_symbol 은 6자리 종목코드여야 합니다: {s.calendar_symbol!r}")
    return s


# ----- 응답 해석 -----

def _hhmmss(value: str) -> dt.time:
    return dt.time(int(value[0:2]), int(value[2:4]), int(value[4:6]))


def parse_minute_rows(rows: Iterable[dict[str, Any]], symbol: str, day: dt.date,
                      session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """KIS output2 행 → MINUTE_COLUMNS DataFrame.

    입력: rows (KIS 응답 output2), symbol, day (요청 날짜), session_start/end (봉 시작 시각 범위, 양 끝 포함)
    출력: 요청 날짜·시간대의 봉만, ts 오름차순, 같은 봉은 하나만. 가격 원, 거래량 주, ts epoch ns (봉 시작)
    다른 날짜 행(휴장일 요청 때 오는 직전 거래일, 페이지 끝의 전날 봉)은 버린다.
    """
    ymd = day.strftime("%Y%m%d")
    records: dict[int, dict[str, Any]] = {}
    for r in rows:
        if r.get("stck_bsop_date") != ymd:
            continue
        t = _hhmmss(str(r["stck_cntg_hour"]))
        if not session_start <= t <= session_end:
            continue
        ts = to_epoch_ns(kst(day, t))
        records[ts] = {
            "ts": ts, "symbol": symbol,
            "open": int(r["stck_oprc"]), "high": int(r["stck_hgpr"]), "low": int(r["stck_lwpr"]),
            "close": int(r["stck_prpr"]), "volume": int(r["cntg_vol"]), "acml_value": int(r["acml_tr_pbmn"]),
        }
    if not records:
        return pd.DataFrame(columns=list(MINUTE_COLUMNS))
    df = pd.DataFrame([records[k] for k in sorted(records)])
    return validate_minutes(df)


def fetch_minute_day(client: KisRestClient, symbol: str, day: dt.date,
                     session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """종목·날짜 하루치 1분봉을 받는다 (session_end 부터 거꾸로 페이지를 넘긴다).

    출력: parse_minute_rows 결과. 그날 데이터가 없으면 빈 DataFrame
    호출 수: 정규장 하루 약 4번. 오류는 KisApiError 그대로 올린다 (부분 결과는 버린다)
    """
    ymd = day.strftime("%Y%m%d")
    hour = session_end
    rows: list[dict[str, Any]] = []
    for _ in range(_MAX_PAGES_PER_DAY):
        resp = client.get(MINUTE_PATH, MINUTE_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_HOUR_1": hour.strftime("%H%M%S"), "FID_INPUT_DATE_1": ymd,
            "FID_PW_DATA_INCU_YN": "N", "FID_FAKE_TICK_INCU_YN": "",
        })
        page = resp.body.get("output2") or []
        same_day = [r for r in page if r.get("stck_bsop_date") == ymd and r.get("stck_cntg_hour")]
        rows.extend(same_day)
        if not same_day or len(page) < MINUTE_PAGE_SIZE:
            break
        earliest = min(_hhmmss(str(r["stck_cntg_hour"])) for r in same_day)
        if earliest <= session_start:
            break
        nxt = (dt.datetime.combine(day, earliest) - dt.timedelta(minutes=1)).time()
        if nxt >= hour:  # 진행이 없으면 멈춘다
            break
        hour = nxt
    else:
        log.warning("%s %s: 페이지 수 상한(%d)에 걸렸습니다", symbol, day, _MAX_PAGES_PER_DAY)
    return parse_minute_rows(rows, symbol, day, session_start, session_end)


def fetch_trading_days(client: KisRestClient, symbol: str, start: dt.date, end: dt.date) -> list[dt.date]:
    """기준 종목 일봉이 있는 날을 거래일로 본다.

    입력: symbol (예: 005930), start·end (양 끝 포함)
    출력: 거래일 목록 (오름차순). 일봉 조회는 한 번에 100일까지라 끝에서부터 거꾸로 넘긴다
    """
    days: set[dt.date] = set()
    upper = end
    while upper >= start:
        resp = client.get(DAILY_PATH, DAILY_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": upper.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D", "FID_ORG_ADJ_PRC": "0",
        })
        got = [dt.datetime.strptime(r["stck_bsop_date"], "%Y%m%d").date()
               for r in resp.body.get("output2") or [] if r.get("stck_bsop_date")]
        got = [d for d in got if start <= d <= upper]
        days.update(got)
        if len(got) < DAILY_PAGE_SIZE:
            break
        upper = min(got) - dt.timedelta(days=1)
    return sorted(days)


# ----- 빈 결과 기록 -----

class EmptyLog:
    """데이터가 없던 종목·날짜 기록 (추가 전용 CSV: symbol,day,checked_at)."""

    def __init__(self, base_dir: Path) -> None:
        self.path = base_dir / EMPTY_LOG_NAME

    def load(self) -> set[tuple[str, dt.date]]:
        if not self.path.is_file():
            return set()
        with self.path.open(encoding="utf-8", newline="") as f:
            return {(row[0], dt.date.fromisoformat(row[1])) for row in csv.reader(f) if len(row) >= 2}

    def add(self, symbol: str, day: dt.date, checked_at: dt.datetime) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow([symbol, day.isoformat(), checked_at.isoformat(timespec="seconds")])
            f.flush()


# ----- 계획·실행 -----

def order_symbols(symbols: Sequence[str], calendar_symbol: str) -> list[str]:
    """기준 종목을 맨 앞에 두고 나머지는 주어진 순서 (중복 제거)."""
    return list(dict.fromkeys([calendar_symbol, *symbols]))


def plan_backfill(symbols: Sequence[str], days: Sequence[dt.date], base_dir: Path,
                  skip: set[tuple[str, dt.date]] | None = None,
                  calendar_symbol: str | None = None) -> list[tuple[dt.date, str]]:
    """받을 (날짜, 종목) 목록. 오래된 날짜부터, 날짜 안에서는 symbols 순서. 저장돼 있거나 skip 에 있으면 뺀다.

    calendar_symbol 이 주어지면 (calendar_symbol, 날짜) 가 skip(빈 결과)에 있는 날짜는 통째로 뺀다.
    """
    skip = skip or set()
    dead = {d for s, d in skip if s == calendar_symbol} if calendar_symbol else set()
    stored = set(storage.list_dates(base_dir))
    tasks: list[tuple[dt.date, str]] = []
    for day in sorted(days):
        if day in dead:
            continue
        done = storage.date_symbols(base_dir, day) if day in stored else set()
        tasks += [(day, sym) for sym in symbols if sym not in done and (sym, day) not in skip]
    return tasks


def in_blackout(now: dt.datetime, settings: MinuteBackfillSettings) -> bool:
    """평일 blackout 시간대(장중)이면 True. 주말은 False. 휴장 평일도 보수적으로 True 로 본다."""
    local = to_kst(now)
    return local.weekday() < 5 and settings.blackout_start <= local.time() < settings.blackout_end


def seconds_until_blackout_end(now: dt.datetime, settings: MinuteBackfillSettings) -> float:
    """blackout 중이면 오늘 blackout_end 까지 남은 초, 아니면 0."""
    if not in_blackout(now, settings):
        return 0.0
    local = to_kst(now)
    return (kst(local.date(), settings.blackout_end) - local).total_seconds()


def last_complete_day(now: dt.datetime, settings: MinuteBackfillSettings) -> dt.date:
    """분봉이 다 나온 마지막 날짜. 오늘 blackout_end 이후면 오늘, 아니면 어제 (거래일 여부는 따로 거른다)."""
    local = to_kst(now)
    today = local.date()
    if local.time() >= settings.blackout_end:
        return today
    return today - dt.timedelta(days=1)


@dataclass
class BackfillResult:
    """백필 실행 결과. stopped: 끝까지 갔으면 "done", 아니면 멈춘 이유."""

    saved: int = 0
    empty: int = 0
    errors: int = 0
    calls: int = 0
    stopped: str = "done"
    error_samples: list[str] = field(default_factory=list)


def run_backfill(client: KisRestClient, tasks: Sequence[tuple[dt.date, str]], base_dir: Path,
                 settings: MinuteBackfillSettings, empty_log: EmptyLog,
                 now: Callable[[], dt.datetime] = now_kst, ignore_blackout: bool = False,
                 progress_every: int = 50) -> BackfillResult:
    """tasks 를 순서대로 받아 저장한다.

    멈추는 경우: blackout 시간대 진입, 호출 한도 초과가 재시도 후에도 계속, 네트워크 오류 재시도 소진,
    종목 오류 연속 max_consecutive_errors 회. 멈춰도 저장된 것은 완료 상태라 다시 실행하면 이어 받는다.
    """
    result = BackfillResult()
    calls_before = client.calls
    consecutive = 0
    dead_days: set[dt.date] = set()
    batch: list[pd.DataFrame] = []
    batch_day: dt.date | None = None

    def flush() -> None:
        nonlocal batch
        if batch and batch_day is not None:
            df = pd.concat(batch, ignore_index=True)
            storage.append_date_part(df, base_dir, batch_day)
            result.saved += len(batch)
        batch = []

    for i, (day, symbol) in enumerate(tasks):
        if day != batch_day:
            flush()
            batch_day = day
        if day in dead_days:
            continue
        if not ignore_blackout and in_blackout(now(), settings):
            result.stopped = "blackout"
            break
        try:
            df = fetch_minute_day(client, symbol, day, settings.session_start, settings.session_end)
        except KisRateLimitError:
            result.stopped = "rate_limit"
            break
        except KisApiError as e:
            if e.code == "network":
                result.stopped = "network"
                break
            result.errors += 1
            consecutive += 1
            if len(result.error_samples) < 20:
                result.error_samples.append(f"{symbol} {day}: {e}")
            log.warning("%s %s 실패: %s", symbol, day, e)
            if consecutive >= settings.max_consecutive_errors:
                result.stopped = "errors"
                break
            continue
        consecutive = 0
        if df.empty:
            empty_log.add(symbol, day, now())
            result.empty += 1
            if symbol == settings.calendar_symbol:
                dead_days.add(day)
                log.info("%s: 기준 종목 분봉이 없어 조회 범위 밖으로 보고 건너뜁니다", day)
        else:
            batch.append(df)
            if len(batch) >= settings.batch_symbols:
                flush()
        if progress_every and (i + 1) % progress_every == 0:
            log.info("진행 %d/%d (%s %s), 저장 %d, 빈 결과 %d, 오류 %d, 호출 %d",
                     i + 1, len(tasks), day, symbol, result.saved, result.empty, result.errors,
                     client.calls - calls_before)
    flush()  # 멈출 때도 다 받은 종목은 저장한다
    result.calls = client.calls - calls_before
    return result
