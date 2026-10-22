"""KIS REST 일봉 수집.

- 기간별 시세(FHKST03010100)로 종목마다 lookback 기간 일봉을 받아 raw/daily/<받은 날짜>/part-NNNNN.parquet 에 묶어 저장한다
- 수정주가는 분할·병합 뒤 과거 값이 바뀌므로, 받은 날짜별 스냅숏으로 쌓는다 (덮어쓰지 않는다)
- 같은 날 다시 실행하면 그 스냅숏에 아직 없는 종목만 받는다
- 날이 바뀌어도 새 거래일이 끝나기 전이면 지난 스냅숏을 이어 받을 수 있다 (resume_snapshot_end)
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from mps.collect import storage
from mps.collect.kis_minute import BackfillResult, DAILY_PAGE_SIZE, DAILY_PATH, DAILY_TR_ID
from mps.collect.kis_rest import KisApiError, KisRateLimitError, KisRestClient
from mps.collect.schema import DAILY_COLUMNS, validate_daily
from mps.common.config import ConfigError, load_market, read_config
from mps.common.timeutil import from_epoch_ns, kst, to_epoch_ns

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DailyBackfillSettings:
    """config/kis.yaml daily_backfill."""

    lookback_days: int
    adjusted: bool
    batch_symbols: int


def load_daily_settings(config_dir: Path | None = None) -> DailyBackfillSettings:
    """kis.yaml 의 daily_backfill 을 읽는다. 검증: lookback·batch 양수."""
    data = read_config("kis.yaml", config_dir)
    try:
        daily_cfg = data["daily_backfill"]
        settings = DailyBackfillSettings(lookback_days=int(daily_cfg["lookback_days"]),
                                         adjusted=bool(daily_cfg["adjusted"]),
                                         batch_symbols=int(daily_cfg["batch_symbols"]))
    except KeyError as e:
        raise ConfigError(f"kis.yaml daily_backfill 에 필수 항목이 없습니다: {e}") from e
    if settings.lookback_days <= 0 or settings.batch_symbols <= 0:
        raise ConfigError("daily_backfill lookback_days, batch_symbols 는 양수여야 합니다")
    return settings


def fetch_daily(client: KisRestClient, symbol: str, start: dt.date, end: dt.date, adjusted: bool,
                close_time: dt.time) -> pd.DataFrame:
    """한 종목 일봉 (start~end, 양 끝 포함).

    출력: DAILY_COLUMNS DataFrame, ts 오름차순. ts = 그날 close_time(장 마감) KST. 가격 원, 거래량 주, 거래대금 원
    한 번에 100일까지라 끝에서부터 거꾸로 넘긴다. 데이터가 없으면 빈 DataFrame
    """
    rows_by_day: dict[dt.date, dict[str, object]] = {}
    # 최근부터 100일씩 거꾸로 받는다
    page_end = end
    while page_end >= start:
        response = client.get(DAILY_PATH, DAILY_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": page_end.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D",
            "FID_ORG_ADJ_PRC": "0" if adjusted else "1",   # 0 = 수정주가, 1 = 원주가
        })
        rows_in_page = 0
        oldest_in_page = page_end
        for row in response.body.get("output2") or []:
            if not row.get("stck_bsop_date"):
                continue
            day = dt.datetime.strptime(row["stck_bsop_date"], "%Y%m%d").date()
            if not start <= day <= page_end:
                continue
            rows_in_page += 1
            oldest_in_page = min(oldest_in_page, day)
            # ts 는 그날 장 마감 시각: 일봉 값은 이 시각 이후에만 알 수 있다 (미래 정보 누출 방지 기준)
            rows_by_day[day] = {
                "ts": to_epoch_ns(kst(day, close_time)), "symbol": symbol,
                "open": int(row["stck_oprc"]), "high": int(row["stck_hgpr"]), "low": int(row["stck_lwpr"]),
                "close": int(row["stck_clpr"]), "volume": int(row["acml_vol"]),
                "value": int(row["acml_tr_pbmn"]),   # 거래대금 (원)
                "adjusted": adjusted,
            }
        # 한 페이지가 덜 찼으면 시작일까지 다 받은 것이다
        if rows_in_page < DAILY_PAGE_SIZE:
            break
        page_end = oldest_in_page - dt.timedelta(days=1)
    if not rows_by_day:
        return pd.DataFrame(columns=list(DAILY_COLUMNS))
    return validate_daily(pd.DataFrame([rows_by_day[day] for day in sorted(rows_by_day)]))


def snapshot_last_day(base_dir: Path, snapshot_day: dt.date) -> dt.date | None:
    """스냅숏에 저장된 일봉의 마지막 날짜 (KST). 스냅숏이 비어 있으면 None. ts 컬럼만 읽는다."""
    last_ts: int | None = None
    for path in storage.date_parts(base_dir, snapshot_day):
        # ts 컬럼만 읽어 part 마다 최댓값을 구한다 (전체를 메모리에 올리지 않는다)
        ts_column = pq.read_table(path, columns=["ts"]).column("ts")
        if len(ts_column):
            part_max = pc.max(ts_column).as_py()
            last_ts = part_max if last_ts is None else max(last_ts, part_max)
    return None if last_ts is None else from_epoch_ns(last_ts).date()


def resume_snapshot_end(base_dir: Path, snapshot_day: dt.date, end_now: dt.date) -> dt.date:
    """지난 스냅숏을 이어 받아도 되는지 확인하고, 그 스냅숏의 조회 끝 날짜를 돌려준다.

    입력: end_now 지금 기준 마지막 완결 거래일 후보 (kis_minute.last_complete_day).
    스냅숏의 마지막 일봉 날짜가 end_now 와 같을 때만 허락한다 (그 뒤로 끝난 거래일이 없어 같은 데이터를 받는다).
    주말·휴장일이 끼어 날짜가 다르면 보수적으로 거절한다. 거절하면 ValueError.
    """
    last = snapshot_last_day(base_dir, snapshot_day)
    if last is None:
        raise ValueError(f"스냅숏 {snapshot_day} 이 비어 있어 이어 받을 수 없습니다")
    if last != end_now:
        raise ValueError(f"스냅숏 {snapshot_day} 의 마지막 일봉 {last} 이 지금 기준 마지막 거래일 {end_now} 과 달라 "
                         "이어 받으면 기간이 섞입니다. 새 스냅숏으로 받으세요")
    return last


def run_daily_backfill(client: KisRestClient, symbols: Sequence[str], base_dir: Path, snapshot_day: dt.date,
                       start: dt.date, end: dt.date, settings: DailyBackfillSettings,
                       config_dir: Path | None = None) -> BackfillResult:
    """symbols 일봉을 받아 snapshot_day 스냅숏 폴더에 batch_symbols 개씩 묶어 저장한다.

    이미 그 스냅숏에 있는 종목은 건너뛴다. 호출 한도·네트워크 오류가 계속되면 멈추고, 다 받은 묶음은 저장한다.
    """
    close_time = load_market(config_dir).session_close
    # 이미 이 스냅숏에 저장된 종목은 빼고 나머지만 받는다 (이어 받기)
    saved_symbols = storage.date_symbols(base_dir, snapshot_day)
    todo = [symbol for symbol in symbols if symbol not in saved_symbols]
    result = BackfillResult()
    calls_before = client.calls
    batch: list[pd.DataFrame] = []

    def flush_batch() -> None:
        """묶음을 스냅숏 폴더에 새 part 하나로 저장하고 비운다."""
        nonlocal batch
        if batch:
            storage.append_date_part(pd.concat(batch, ignore_index=True), base_dir, snapshot_day)
            result.saved += len(batch)
        batch = []

    for index, symbol in enumerate(todo):
        try:
            symbol_daily = fetch_daily(client, symbol, start, end, settings.adjusted, close_time)
        except KisRateLimitError:
            result.stopped = "rate_limit"
            break
        except KisApiError as e:
            if e.code == "network":
                result.stopped = "network"
                break
            result.errors += 1
            if len(result.error_samples) < 20:
                result.error_samples.append(f"{symbol}: {e}")
            log.warning("%s 일봉 실패: %s", symbol, e)
            continue
        if symbol_daily.empty:
            result.empty += 1
            continue
        batch.append(symbol_daily)
        if len(batch) >= settings.batch_symbols:
            flush_batch()
            log.info("일봉 진행 %d/%d, 저장 %d, 호출 %d", index + 1, len(todo), result.saved,
                     client.calls - calls_before)
    flush_batch()  # 멈춰도 다 받은 종목은 저장한다
    result.calls = client.calls - calls_before
    return result
