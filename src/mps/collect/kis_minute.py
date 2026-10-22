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

# KIS REST 경로와 거래 ID (시세 조회 TR 은 모의·실전이 같다)
MINUTE_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
MINUTE_TR_ID: str = "FHKST03010230"
DAILY_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
DAILY_TR_ID: str = "FHKST03010100"

# KIS 응답 한 번의 최대 행 수 (API 고정값)
MINUTE_PAGE_SIZE: int = 120
DAILY_PAGE_SIZE: int = 100
# 하루치 분봉 조회 페이지 수 상한 (정규장 381개 봉 = 4페이지. 응답 이상으로 끝없이 도는 것을 막는다)
_MAX_PAGES_PER_DAY: int = 12

# 빈 결과 기록 파일 이름 (raw/minute/ 바로 아래)
EMPTY_LOG_NAME: str = "_empty.csv"


@dataclass(frozen=True)
class MinuteBackfillSettings:
    """config/kis.yaml minute_backfill. 시각은 KST 벽시계 time."""

    session_start: dt.time        # 받을 첫 봉 시각 (09:00)
    session_end: dt.time          # 받을 마지막 봉 시각 (15:30 종가 단일가 봉)
    blackout_start: dt.time       # 장중 백필 금지 시작 (08:30)
    blackout_end: dt.time         # 장중 백필 금지 끝 (15:40)
    lookback_days: int            # 오늘부터 며칠 전(달력)까지 시도할지
    calendar_symbol: str          # 거래일·조회 범위 판정용 기준 종목 (005930)
    max_consecutive_errors: int   # 종목 오류가 연속 이만큼이면 멈춘다
    batch_symbols: int            # part 파일 하나에 묶는 종목 수
    retry_wait_minutes: float     # --keep-going 재시도 대기 (분)


def load_backfill_settings(config_dir: Path | None = None) -> MinuteBackfillSettings:
    """kis.yaml 의 minute_backfill 을 읽는다. 검증: 시작 < 끝, lookback·오류 한도 양수, 기준 종목 6자리."""
    data = read_config("kis.yaml", config_dir)
    try:
        backfill_cfg = data["minute_backfill"]
        settings = MinuteBackfillSettings(
            session_start=parse_hhmm(backfill_cfg["session_start"], "session_start"),
            session_end=parse_hhmm(backfill_cfg["session_end"], "session_end"),
            blackout_start=parse_hhmm(backfill_cfg["blackout_start"], "blackout_start"),
            blackout_end=parse_hhmm(backfill_cfg["blackout_end"], "blackout_end"),
            lookback_days=int(backfill_cfg["lookback_days"]),
            calendar_symbol=str(backfill_cfg["calendar_symbol"]),
            max_consecutive_errors=int(backfill_cfg["max_consecutive_errors"]),
            batch_symbols=int(backfill_cfg["batch_symbols"]),
            retry_wait_minutes=float(backfill_cfg["retry_wait_minutes"]),
        )
    except KeyError as e:
        raise ConfigError(f"kis.yaml minute_backfill 에 필수 항목이 없습니다: {e}") from e
    if not settings.session_start < settings.session_end or not settings.blackout_start < settings.blackout_end:
        raise ConfigError("minute_backfill 시각은 시작 < 끝 이어야 합니다")
    if min(settings.lookback_days, settings.max_consecutive_errors, settings.batch_symbols,
           settings.retry_wait_minutes) <= 0:
        raise ConfigError("lookback_days, max_consecutive_errors, batch_symbols 는 양수여야 합니다")
    if not (len(settings.calendar_symbol) == 6 and settings.calendar_symbol.isdigit()):
        raise ConfigError(f"calendar_symbol 은 6자리 종목코드여야 합니다: {settings.calendar_symbol!r}")
    return settings


# ----- 응답 해석 -----

def _parse_hhmmss(value: str) -> dt.time:
    """KIS 시각 문자열 'HHMMSS' → time."""
    return dt.time(int(value[0:2]), int(value[2:4]), int(value[4:6]))


def parse_minute_rows(rows: Iterable[dict[str, Any]], symbol: str, day: dt.date,
                      session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """KIS output2 행 → MINUTE_COLUMNS DataFrame.

    입력: rows (KIS 응답 output2), symbol, day (요청 날짜), session_start/end (봉 시작 시각 범위, 양 끝 포함)
    출력: 요청 날짜·시간대의 봉만, ts 오름차순, 같은 봉은 하나만. 가격 원, 거래량 주, ts epoch ns (봉 시작)
    다른 날짜 행(휴장일 요청 때 오는 직전 거래일, 페이지 끝의 전날 봉)은 버린다.
    """
    request_ymd = day.strftime("%Y%m%d")
    # 봉 시작 시각(ts) → 행. 페이지가 겹쳐 같은 봉이 두 번 와도 하나만 남는다
    bars_by_ts: dict[int, dict[str, Any]] = {}
    for row in rows:
        # 휴장일을 요청하면 KIS 는 직전 거래일 봉을 준다. 요청한 날짜가 아니면 버린다
        if row.get("stck_bsop_date") != request_ymd:
            continue
        bar_time = _parse_hhmmss(str(row["stck_cntg_hour"]))
        # 정규장 밖 봉(15:31 이후 시간외 등)은 받지 않는다
        if not session_start <= bar_time <= session_end:
            continue
        ts = to_epoch_ns(kst(day, bar_time))
        # KIS 필드 → 저장 컬럼 (값은 모두 문자열로 와서 정수로 바꾼다)
        bars_by_ts[ts] = {
            "ts": ts, "symbol": symbol,
            "open": int(row["stck_oprc"]),          # 시가
            "high": int(row["stck_hgpr"]),          # 고가
            "low": int(row["stck_lwpr"]),           # 저가
            "close": int(row["stck_prpr"]),         # 종가 (그 분의 마지막 체결가)
            "volume": int(row["cntg_vol"]),         # 그 분의 체결량 (주)
            "acml_value": int(row["acml_tr_pbmn"]),  # 그날 그 분까지의 누적 거래대금 (원)
        }
    if not bars_by_ts:
        return pd.DataFrame(columns=list(MINUTE_COLUMNS))
    # 시각 오름차순으로 정렬해 스키마 검증 (ts 오름차순이 아니면 SchemaError)
    minutes = pd.DataFrame([bars_by_ts[ts] for ts in sorted(bars_by_ts)])
    return validate_minutes(minutes)


def fetch_minute_day(client: KisRestClient, symbol: str, day: dt.date,
                     session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """종목·날짜 하루치 1분봉을 받는다 (session_end 부터 거꾸로 페이지를 넘긴다).

    출력: parse_minute_rows 결과. 그날 데이터가 없으면 빈 DataFrame
    호출 수: 정규장 하루 약 4번. 오류는 KisApiError 그대로 올린다 (부분 결과는 버린다)
    """
    request_ymd = day.strftime("%Y%m%d")
    # KIS 는 "이 시각 이전" 봉을 최근 것부터 120개씩 준다. 마지막 봉(15:30)부터 거꾸로 내려간다
    page_hour = session_end
    collected_rows: list[dict[str, Any]] = []
    for _ in range(_MAX_PAGES_PER_DAY):
        response = client.get(MINUTE_PATH, MINUTE_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J",           # J = 주식(KRX)
            "FID_INPUT_ISCD": symbol,
            "FID_INPUT_HOUR_1": page_hour.strftime("%H%M%S"),
            "FID_INPUT_DATE_1": request_ymd,
            "FID_PW_DATA_INCU_YN": "N",              # 과거 데이터 포함 안 함 (요청 날짜만)
            "FID_FAKE_TICK_INCU_YN": "",
        })
        page = response.body.get("output2") or []
        # 페이지 끝에는 전날 봉이 섞여 올 수 있어 요청 날짜 행만 모은다
        same_day_rows = [row for row in page if row.get("stck_bsop_date") == request_ymd and row.get("stck_cntg_hour")]
        collected_rows.extend(same_day_rows)
        # 요청 날짜 행이 없거나 페이지가 덜 찼으면 그날 봉은 다 받은 것이다
        if not same_day_rows or len(page) < MINUTE_PAGE_SIZE:
            break
        earliest = min(_parse_hhmmss(str(row["stck_cntg_hour"])) for row in same_day_rows)
        # 장 시작 봉까지 내려왔으면 끝
        if earliest <= session_start:
            break
        # 다음 페이지는 이번 페이지의 가장 이른 봉 1분 전부터
        next_hour = (dt.datetime.combine(day, earliest) - dt.timedelta(minutes=1)).time()
        # 시각이 앞으로 가지 않으면(응답 이상) 무한 반복을 막기 위해 멈춘다
        if next_hour >= page_hour:
            break
        page_hour = next_hour
    else:
        log.warning("%s %s: 페이지 수 상한(%d)에 걸렸습니다", symbol, day, _MAX_PAGES_PER_DAY)
    return parse_minute_rows(collected_rows, symbol, day, session_start, session_end)


def fetch_trading_days(client: KisRestClient, symbol: str, start: dt.date, end: dt.date) -> list[dt.date]:
    """기준 종목 일봉이 있는 날을 거래일로 본다.

    입력: symbol (예: 005930), start·end (양 끝 포함)
    출력: 거래일 목록 (오름차순). 일봉 조회는 한 번에 100일까지라 끝에서부터 거꾸로 넘긴다
    """
    trading_days: set[dt.date] = set()
    page_end = end
    while page_end >= start:
        response = client.get(DAILY_PATH, DAILY_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": page_end.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D",   # D = 일봉
            "FID_ORG_ADJ_PRC": "0",       # 0 = 수정주가 (거래일 판정에는 상관없다)
        })
        page_days = [dt.datetime.strptime(row["stck_bsop_date"], "%Y%m%d").date()
                     for row in response.body.get("output2") or [] if row.get("stck_bsop_date")]
        page_days = [day for day in page_days if start <= day <= page_end]
        trading_days.update(page_days)
        # 100일보다 적게 왔으면 시작일까지 다 받은 것이다
        if len(page_days) < DAILY_PAGE_SIZE:
            break
        # 다음 페이지는 이번 페이지 가장 이른 날 하루 전까지
        page_end = min(page_days) - dt.timedelta(days=1)
    return sorted(trading_days)


# ----- 빈 결과 기록 -----

class EmptyResultLog:
    """데이터가 없던 종목·날짜 기록 (추가 전용 CSV: symbol,day,checked_at)."""

    def __init__(self, base_dir: Path) -> None:
        self.path = base_dir / EMPTY_LOG_NAME

    def load(self) -> set[tuple[str, dt.date]]:
        """기록된 (종목, 날짜) 집합. 파일이 없으면 빈 집합."""
        if not self.path.is_file():
            return set()
        with self.path.open(encoding="utf-8", newline="") as file:
            return {(row[0], dt.date.fromisoformat(row[1])) for row in csv.reader(file) if len(row) >= 2}

    def add(self, symbol: str, day: dt.date, checked_at: dt.datetime) -> None:
        """한 줄 추가. 기존 줄은 고치지 않는다 (raw/ 추가 전용 규칙)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow([symbol, day.isoformat(), checked_at.isoformat(timespec="seconds")])
            # 바로 디스크로 내려 끊겨도 기록이 남게 한다
            file.flush()


# ----- 계획·실행 -----

def order_symbols(symbols: Sequence[str], calendar_symbol: str) -> list[str]:
    """기준 종목을 맨 앞에 두고 나머지는 주어진 순서 (중복 제거)."""
    # dict.fromkeys 는 순서를 지키며 중복을 없앤다
    return list(dict.fromkeys([calendar_symbol, *symbols]))


def plan_backfill(symbols: Sequence[str], days: Sequence[dt.date], base_dir: Path,
                  skip: set[tuple[str, dt.date]] | None = None,
                  calendar_symbol: str | None = None) -> list[tuple[dt.date, str]]:
    """받을 (날짜, 종목) 목록. 오래된 날짜부터, 날짜 안에서는 symbols 순서. 저장돼 있거나 skip 에 있으면 뺀다.

    calendar_symbol 이 주어지면 (calendar_symbol, 날짜) 가 skip(빈 결과)에 있는 날짜는 통째로 뺀다.
    """
    skip = skip or set()
    # 기준 종목조차 비어 있던 날 = 조회 범위 밖. 그날은 다른 종목도 묻지 않는다
    out_of_range_days = {day for symbol, day in skip if symbol == calendar_symbol} if calendar_symbol else set()
    stored_days = set(storage.list_dates(base_dir))
    tasks: list[tuple[dt.date, str]] = []
    # 가장 오래된 날부터: KIS 조회 범위는 매일 하루씩 줄어 오래된 날이 먼저 사라진다
    for day in sorted(days):
        if day in out_of_range_days:
            continue
        saved_symbols = storage.date_symbols(base_dir, day) if day in stored_days else set()
        tasks += [(day, symbol) for symbol in symbols if symbol not in saved_symbols and (symbol, day) not in skip]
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
    # 15:40 이후면 오늘 15:30 봉까지 다 나왔다고 본다
    if local.time() >= settings.blackout_end:
        return today
    return today - dt.timedelta(days=1)


@dataclass
class BackfillResult:
    """백필 실행 결과. stopped: 끝까지 갔으면 "done", 아니면 멈춘 이유."""

    saved: int = 0          # 저장한 종목·날짜 수
    empty: int = 0          # 데이터가 없던 종목·날짜 수
    errors: int = 0         # 종목 오류 수
    calls: int = 0          # 이번 실행의 KIS 호출 수
    stopped: str = "done"   # done | blackout | rate_limit | network | errors
    error_samples: list[str] = field(default_factory=list)


def run_backfill(client: KisRestClient, tasks: Sequence[tuple[dt.date, str]], base_dir: Path,
                 settings: MinuteBackfillSettings, empty_log: EmptyResultLog,
                 now: Callable[[], dt.datetime] = now_kst, ignore_blackout: bool = False,
                 progress_every: int = 50) -> BackfillResult:
    """tasks 를 순서대로 받아 저장한다.

    멈추는 경우: blackout 시간대 진입, 호출 한도 초과가 재시도 후에도 계속, 네트워크 오류 재시도 소진,
    종목 오류 연속 max_consecutive_errors 회. 멈춰도 저장된 것은 완료 상태라 다시 실행하면 이어 받는다.
    """
    result = BackfillResult()
    calls_before = client.calls
    consecutive_errors = 0
    # 이번 실행 중 기준 종목이 비어 범위 밖으로 판정된 날
    out_of_range_days: set[dt.date] = set()
    # 아직 저장하지 않은 같은 날짜 종목들의 분봉 묶음
    batch: list[pd.DataFrame] = []
    batch_day: dt.date | None = None

    def flush_batch() -> None:
        """묶음을 그 날짜 폴더에 새 part 파일 하나로 저장하고 비운다."""
        nonlocal batch
        if batch and batch_day is not None:
            storage.append_date_part(pd.concat(batch, ignore_index=True), base_dir, batch_day)
            result.saved += len(batch)
        batch = []

    for task_index, (day, symbol) in enumerate(tasks):
        # 날짜가 바뀌면 이전 날짜 묶음을 저장한다 (part 는 날짜 폴더 단위)
        if day != batch_day:
            flush_batch()
            batch_day = day
        if day in out_of_range_days:
            continue
        # 장중이 되면 멈춘다 (같은 앱 키를 쓰는 다른 작업에 호출 한도를 남긴다)
        if not ignore_blackout and in_blackout(now(), settings):
            result.stopped = "blackout"
            break
        try:
            day_minutes = fetch_minute_day(client, symbol, day, settings.session_start, settings.session_end)
        except KisRateLimitError:
            # 재시도 후에도 한도 초과면 지금은 더 받을 수 없다
            result.stopped = "rate_limit"
            break
        except KisApiError as e:
            # 네트워크가 끊기면 이 종목 문제가 아니므로 멈추고 나중에 이어 받는다
            if e.code == "network":
                result.stopped = "network"
                break
            # 그 밖의 오류는 이 종목만 건너뛴다. 연속으로 너무 많으면 뭔가 잘못된 것이니 멈춘다
            result.errors += 1
            consecutive_errors += 1
            if len(result.error_samples) < 20:
                result.error_samples.append(f"{symbol} {day}: {e}")
            log.warning("%s %s 실패: %s", symbol, day, e)
            if consecutive_errors >= settings.max_consecutive_errors:
                result.stopped = "errors"
                break
            continue
        consecutive_errors = 0
        if day_minutes.empty:
            # 빈 결과는 기록해 두고 다음에 다시 묻지 않는다
            empty_log.add(symbol, day, now())
            result.empty += 1
            if symbol == settings.calendar_symbol:
                out_of_range_days.add(day)
                log.info("%s: 기준 종목 분봉이 없어 조회 범위 밖으로 보고 건너뜁니다", day)
        else:
            batch.append(day_minutes)
            if len(batch) >= settings.batch_symbols:
                flush_batch()
        if progress_every and (task_index + 1) % progress_every == 0:
            log.info("진행 %d/%d (%s %s), 저장 %d, 빈 결과 %d, 오류 %d, 호출 %d",
                     task_index + 1, len(tasks), day, symbol, result.saved, result.empty, result.errors,
                     client.calls - calls_before)
    flush_batch()  # 멈출 때도 다 받은 종목은 저장한다
    result.calls = client.calls - calls_before
    return result
