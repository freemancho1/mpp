"""KIS 시세 조회: 일봉·1분봉을 받아 저장소 형식의 DataFrame 으로 바꾼다.

- 이 파일은 DB 를 모른다. 받고 해석하는 데까지만 하고, 저장은 daily.py·minute.py 가 한다
  (catalog probe 처럼 저장하지 않고 확인만 할 때도 같은 함수를 쓴다)
- 시세 조회 TR 은 모의·실전 서버가 같다
- 수집 모듈이 쓰는 KIS 클라이언트는 quote_client() 로 만든다: .env QUOTE_SERVER 서버, 이 파일의 TR 만 허용하는 조회 전용
- 오류는 KisApiError 그대로 올린다. 하루치·한 종목치를 다 받지 못하면 부분 결과는 버린다
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from mps.common.timeutil import KST, kst
from mps.kis.rest import KisRestClient, load_quote_credentials, load_quote_settings
from mps.store.daily_bars import DAILY_COLUMNS
from mps.store.minute_bars import MINUTE_COLUMNS

log = logging.getLogger(__name__)

# KIS REST 경로와 거래 ID (KIS API 고정값)
MINUTE_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
MINUTE_TR_ID: str = "FHKST03010230"      # 주식일별분봉조회: 과거 날짜의 1분봉
DAILY_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice"
DAILY_TR_ID: str = "FHKST03010100"       # 국내주식기간별시세 (일봉)
INDEX_DAILY_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-daily-indexchartprice"
INDEX_DAILY_TR_ID: str = "FHKUP03500100"   # 국내주식업종기간별시세 (지수 일봉)
INDEX_MINUTE_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-time-indexchartprice"
INDEX_MINUTE_TR_ID: str = "FHKUP03500200"  # 업종 분봉조회 (지수 분봉)
INVESTOR_DAILY_PATH: str = "/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily"
INVESTOR_DAILY_TR_ID: str = "FHPTJ04160001"   # 종목별 투자자매매동향(일별)
INVESTOR_RECENT_PATH: str = "/uapi/domestic-stock/v1/quotations/inquire-investor"
INVESTOR_RECENT_TR_ID: str = "FHKST01010900"  # 주식현재가 투자자 (최근 30일, 위 TR 이 짧을 때 대신)
# 수집 클라이언트가 보낼 수 있는 TR 전부 (모두 시세 조회 FH*). 실서버 키로 주문·계좌 조회가 나가지 않게 여기로 묶는다
QUOTE_TR_IDS: frozenset[str] = frozenset({MINUTE_TR_ID, DAILY_TR_ID, INDEX_DAILY_TR_ID, INDEX_MINUTE_TR_ID,
                                          INVESTOR_DAILY_TR_ID, INVESTOR_RECENT_TR_ID})

# 응답 한 번의 최대 행 수 (KIS API 고정값)
MINUTE_PAGE_SIZE: int = 120
DAILY_PAGE_SIZE: int = 100
# 하루치 분봉 조회 페이지 수 상한 (정규장 381봉 = 4페이지). 응답 이상으로 끝없이 도는 것을 막는다
_MAX_MINUTE_PAGES: int = 12


class QuoteFormatError(ValueError):
    """응답 값이 시세로서 말이 안 될 때 (고가 < 저가, 음수 등)."""


# ----- 1분봉 -----

def _parse_hhmmss(value: str) -> dt.time:
    """KIS 시각 문자열 'HHMMSS' → time."""
    return dt.time(int(value[0:2]), int(value[2:4]), int(value[4:6]))


def parse_minute_rows(rows: Iterable[dict[str, Any]], symbol: str, day: dt.date,
                      session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """KIS 분봉 응답(output2) 행 → MINUTE_COLUMNS DataFrame.

    입력: rows, symbol, day (요청 날짜), session_start·end (받을 봉 시작 시각 범위, 양 끝 포함)
    출력: 요청 날짜·시간대 봉만, ts(KST 시각, 봉 시작) 오름차순, 같은 봉은 하나만. 가격 원, 거래량 주
    다른 날짜 행은 버린다: 휴장일을 요청하면 KIS 가 직전 거래일 봉을 주고, 페이지 끝에 전날 봉이 섞인다.
    """
    request_ymd = day.strftime("%Y%m%d")
    # 봉 시작 시각 → 행. 페이지가 겹쳐 같은 봉이 두 번 와도 하나만 남는다
    bars: dict[dt.time, dict[str, Any]] = {}
    for row in rows:
        if row.get("stck_bsop_date") != request_ymd or not row.get("stck_cntg_hour"):
            continue
        bar_time = _parse_hhmmss(str(row["stck_cntg_hour"]))
        # 정규장 밖 봉(15:31 이후 시간외 등)은 받지 않는다
        if not session_start <= bar_time <= session_end:
            continue
        # KIS 값은 모두 문자열로 온다
        bars[bar_time] = {
            "symbol": symbol, "ts": kst(day, bar_time),
            "open": int(row["stck_oprc"]),            # 시가
            "high": int(row["stck_hgpr"]),            # 고가
            "low": int(row["stck_lwpr"]),             # 저가
            "close": int(row["stck_prpr"]),           # 종가 (그 분의 마지막 체결가)
            "volume": int(row["cntg_vol"]),           # 그 1분 체결량 (주)
            "acml_value": int(row["acml_tr_pbmn"]),   # 그날 그 분까지의 누적 거래대금 (원)
        }
    if not bars:
        return _empty_minutes()
    frame = pd.DataFrame([bars[bar_time] for bar_time in sorted(bars)], columns=list(MINUTE_COLUMNS))
    frame["ts"] = pd.to_datetime(frame["ts"]).dt.tz_convert(KST)
    _check_ohlcv(frame, f"{symbol} {day}")
    return frame


def quote_client(config_dir: Path | None = None, env_file: Path | None = None,
                 environ: Mapping[str, str] | None = None) -> KisRestClient:
    """시세 수집용 조회 전용 KIS 클라이언트를 만든다.

    입력: config_dir·env_file·environ (load_quote_settings 로 넘긴다)
    출력: KisRestClient (서버는 .env QUOTE_SERVER, 키는 load_quote_credentials, QUOTE_TR_IDS 만 허용)
    예외: calls_enabled 가 꺼져 있으면 KisCallsDisabledError, 키가 없으면 ConfigError
    """
    settings = load_quote_settings(config_dir, env_file, environ)
    credentials = load_quote_credentials(settings.mode, env_file, environ)
    return KisRestClient(settings, credentials, allowed_get_tr_ids=QUOTE_TR_IDS)


def fetch_minute_day(client: KisRestClient, symbol: str, day: dt.date,
                     session_start: dt.time, session_end: dt.time) -> pd.DataFrame:
    """종목·날짜 하루치 1분봉을 받는다.

    KIS 는 "이 시각 이전" 봉을 최근 것부터 120개씩 준다. 그래서 session_end 부터 거꾸로 페이지를 넘긴다.
    출력: parse_minute_rows 결과 (그날 데이터가 없으면 빈 DataFrame). 호출 수: 정규장 하루 약 4번
    """
    request_ymd = day.strftime("%Y%m%d")
    page_hour = session_end
    collected: list[dict[str, Any]] = []
    for _ in range(_MAX_MINUTE_PAGES):
        response = client.get(MINUTE_PATH, MINUTE_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J",            # J = 주식(KRX)
            "FID_INPUT_ISCD": symbol,
            "FID_INPUT_HOUR_1": page_hour.strftime("%H%M%S"),
            "FID_INPUT_DATE_1": request_ymd,
            "FID_PW_DATA_INCU_YN": "N",               # 과거 데이터 포함 안 함 (요청 날짜만)
            "FID_FAKE_TICK_INCU_YN": "",
        })
        page = response.body.get("output2") or []
        same_day = [row for row in page if row.get("stck_bsop_date") == request_ymd and row.get("stck_cntg_hour")]
        collected.extend(same_day)
        # 요청 날짜 행이 없거나 페이지가 덜 찼으면 그날 봉은 다 받은 것이다
        if not same_day or len(page) < MINUTE_PAGE_SIZE:
            break
        earliest = min(_parse_hhmmss(str(row["stck_cntg_hour"])) for row in same_day)
        if earliest <= session_start:
            break
        # 다음 페이지는 이번 페이지의 가장 이른 봉 1분 전부터
        next_hour = (dt.datetime.combine(day, earliest) - dt.timedelta(minutes=1)).time()
        # 시각이 앞으로 가지 않으면(응답 이상) 무한 반복을 막기 위해 멈춘다
        if next_hour >= page_hour:
            break
        page_hour = next_hour
    else:
        log.warning("%s %s: 분봉 페이지 수 상한(%d)에 걸렸습니다", symbol, day, _MAX_MINUTE_PAGES)
    return parse_minute_rows(collected, symbol, day, session_start, session_end)


def _empty_minutes() -> pd.DataFrame:
    frame = pd.DataFrame(columns=list(MINUTE_COLUMNS))
    frame["ts"] = pd.Series([], dtype="datetime64[ns, Asia/Seoul]")
    return frame


# ----- 일봉 -----

def parse_daily_rows(rows: Iterable[dict[str, Any]], symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """KIS 일봉 응답(output2) 행 → DAILY_COLUMNS DataFrame (start~end 만, date 오름차순)."""
    by_day: dict[dt.date, dict[str, Any]] = {}
    for row in rows:
        if not row.get("stck_bsop_date"):
            continue
        day = dt.datetime.strptime(row["stck_bsop_date"], "%Y%m%d").date()
        if not start <= day <= end:
            continue
        by_day[day] = {
            "symbol": symbol, "date": day,
            "open": int(row["stck_oprc"]), "high": int(row["stck_hgpr"]), "low": int(row["stck_lwpr"]),
            "close": int(row["stck_clpr"]),
            "volume": int(row["acml_vol"]),         # 그날 거래량 (주)
            "value": int(row["acml_tr_pbmn"]),      # 그날 거래대금 (원)
        }
    frame = pd.DataFrame([by_day[day] for day in sorted(by_day)], columns=list(DAILY_COLUMNS))
    if not frame.empty:
        _check_ohlcv(frame, f"{symbol} 일봉")
    return frame


def fetch_daily(client: KisRestClient, symbol: str, start: dt.date, end: dt.date, adjusted: bool) -> pd.DataFrame:
    """한 종목 일봉 (start~end, 양 끝 포함).

    한 번에 100일까지라 end 에서부터 거꾸로 페이지를 넘긴다. 1년치 ≈ 3번 호출.
    출력: DAILY_COLUMNS DataFrame (데이터가 없으면 빈 DataFrame). adjusted=True 면 수정주가
    """
    rows: list[dict[str, Any]] = []
    page_end = end
    while page_end >= start:
        response = client.get(DAILY_PATH, DAILY_TR_ID, {
            "FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol,
            "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": page_end.strftime("%Y%m%d"),
            "FID_PERIOD_DIV_CODE": "D",                    # D = 일봉
            "FID_ORG_ADJ_PRC": "0" if adjusted else "1",   # 0 = 수정주가, 1 = 원주가
        })
        page = [row for row in response.body.get("output2") or [] if row.get("stck_bsop_date")]
        page_days = [dt.datetime.strptime(row["stck_bsop_date"], "%Y%m%d").date() for row in page]
        in_range = [day for day in page_days if start <= day <= page_end]
        rows.extend(page)
        # 100일보다 적게 왔으면 시작일까지 다 받은 것이다
        if len(in_range) < DAILY_PAGE_SIZE:
            break
        page_end = min(in_range) - dt.timedelta(days=1)
    return parse_daily_rows(rows, symbol, start, end)


# ----- 검사 -----

def _check_ohlcv(frame: pd.DataFrame, label: str) -> None:
    """시세로서 말이 되는지 확인한다. 잘못된 값을 저장하면 학습 내내 퍼지므로 받을 때 막는다.

    0 원 봉은 허용한다: 거래정지일에 KIS 가 0 을 줄 수 있어 학습 모듈에서 걸러 낸다.
    """
    if (frame[["open", "high", "low", "close", "volume"]] < 0).any().any():
        raise QuoteFormatError(f"{label}: 음수 값이 있습니다")
    priced = frame[frame["high"] > 0]
    bad = priced[(priced["high"] < priced["low"])
                 | (priced["high"] < priced[["open", "close"]].max(axis=1))
                 | (priced["low"] > priced[["open", "close"]].min(axis=1))]
    if not bad.empty:
        raise QuoteFormatError(f"{label}: 고가·저가가 시가·종가를 감싸지 않는 봉 {len(bad)}개")
