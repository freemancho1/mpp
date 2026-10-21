"""KIS REST 일봉 수집.

- 기간별 시세(FHKST03010100)로 종목마다 lookback 기간 일봉을 받아 raw/daily/<받은 날짜>/part-NNNNN.parquet 에 묶어 저장한다
- 수정주가는 분할·병합 뒤 과거 값이 바뀌므로, 받은 날짜별 스냅숏으로 쌓는다 (덮어쓰지 않는다)
- 같은 날 다시 실행하면 그 스냅숏에 아직 없는 종목만 받는다
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mps.collect import storage
from mps.collect.kis_minute import BackfillResult, DAILY_PAGE_SIZE, DAILY_PATH, DAILY_TR_ID
from mps.collect.kis_rest import KisApiError, KisRateLimitError, KisRestClient
from mps.collect.schema import DAILY_COLUMNS, validate_daily
from mps.common.config import ConfigError, load_market, read_config
from mps.common.timeutil import kst, to_epoch_ns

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
        d = data["daily_backfill"]
        s = DailyBackfillSettings(lookback_days=int(d["lookback_days"]), adjusted=bool(d["adjusted"]),
                                  batch_symbols=int(d["batch_symbols"]))
    except KeyError as e:
        raise ConfigError(f"kis.yaml daily_backfill 에 필수 항목이 없습니다: {e}") from e
    if s.lookback_days <= 0 or s.batch_symbols <= 0:
        raise ConfigError("daily_backfill lookback_days, batch_symbols 는 양수여야 합니다")
    return s


def fetch_daily(client: KisRestClient, symbol: str, start: dt.date, end: dt.date, adjusted: bool,
                close_time: dt.time) -> pd.DataFrame:
    """한 종목 일봉 (start~end, 양 끝 포함).

    출력: DAILY_COLUMNS DataFrame, ts 오름차순. ts = 그날 close_time(장 마감) KST. 가격 원, 거래량 주, 거래대금 원
    한 번에 100일까지라 끝에서부터 거꾸로 넘긴다. 데이터가 없으면 빈 DataFrame
    """
    rows: dict[dt.date, dict[str, object]] = {}
    upper = end
    while upper >= start:
        resp = client.get(DAILY_PATH, DAILY_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": upper.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D", "FID_ORG_ADJ_PRC": "0" if adjusted else "1",
        })
        got = 0
        oldest = upper
        for r in resp.body.get("output2") or []:
            if not r.get("stck_bsop_date"):
                continue
            day = dt.datetime.strptime(r["stck_bsop_date"], "%Y%m%d").date()
            if not start <= day <= upper:
                continue
            got += 1
            oldest = min(oldest, day)
            rows[day] = {
                "ts": to_epoch_ns(kst(day, close_time)), "symbol": symbol,
                "open": int(r["stck_oprc"]), "high": int(r["stck_hgpr"]), "low": int(r["stck_lwpr"]),
                "close": int(r["stck_clpr"]), "volume": int(r["acml_vol"]), "value": int(r["acml_tr_pbmn"]),
                "adjusted": adjusted,
            }
        if got < DAILY_PAGE_SIZE:
            break
        upper = oldest - dt.timedelta(days=1)
    if not rows:
        return pd.DataFrame(columns=list(DAILY_COLUMNS))
    return validate_daily(pd.DataFrame([rows[d] for d in sorted(rows)]))


def run_daily_backfill(client: KisRestClient, symbols: Sequence[str], base_dir: Path, snapshot_day: dt.date,
                       start: dt.date, end: dt.date, settings: DailyBackfillSettings,
                       config_dir: Path | None = None) -> BackfillResult:
    """symbols 일봉을 받아 snapshot_day 스냅숏 폴더에 batch_symbols 개씩 묶어 저장한다.

    이미 그 스냅숏에 있는 종목은 건너뛴다. 호출 한도·네트워크 오류가 계속되면 멈추고, 다 받은 묶음은 저장한다.
    """
    close_time = load_market(config_dir).session_close
    done = storage.date_symbols(base_dir, snapshot_day)
    todo = [s for s in symbols if s not in done]
    result = BackfillResult()
    calls_before = client.calls
    batch: list[pd.DataFrame] = []

    def flush() -> None:
        nonlocal batch
        if batch:
            storage.append_date_part(pd.concat(batch, ignore_index=True), base_dir, snapshot_day)
            result.saved += len(batch)
        batch = []

    for i, symbol in enumerate(todo):
        try:
            df = fetch_daily(client, symbol, start, end, settings.adjusted, close_time)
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
        if df.empty:
            result.empty += 1
            continue
        batch.append(df)
        if len(batch) >= settings.batch_symbols:
            flush()
            log.info("일봉 진행 %d/%d, 저장 %d, 호출 %d", i + 1, len(todo), result.saved,
                     client.calls - calls_before)
    flush()
    result.calls = client.calls - calls_before
    return result
