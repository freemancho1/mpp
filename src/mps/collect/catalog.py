"""수집 대상 탐색: 마스터에 어떤 종류가 있는지 보고, KIS 데이터가 나오는지 확인한다.

쓰는 흐름 (scripts/collect.py catalog / targets)
1. catalog groups       : 증권 그룹별 종목 수 (주권·ETF·ETN·리츠 …)        → DB 만 읽음
2. catalog search 이름   : 종목 찾기                                           → DB 만 읽음
3. catalog probe 코드    : 그 종목 일봉·분봉이 KIS 에서 나오는지 확인 (저장 안 함) → KIS 호출 약 5~7번
   catalog raw 종류        : 새 시세 TR(지수·투자자) 원 응답을 한 번 받아 본다 (DB 저장 안 함) → KIS 호출 1번
4. targets add 코드      : 학습에 도움이 될 것 같으면 수집 대상(manual)에 넣는다
다음 minute 실행부터 그 종목 분봉도 받는다. 일봉은 daily 실행 때 함께 받는다.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

from mps.collect.minute import MinuteSettings
from mps.collect import quotes
from mps.collect.quotes import fetch_daily, fetch_minute_day
from mps.kis.rest import KisRestClient
from mps.store import Store

# KRX 증권그룹 코드 (KIS 마스터 group 필드). 화면에 이름을 붙일 때만 쓴다
GROUP_NAMES: dict[str, str] = {
    "ST": "주권", "MF": "증권투자회사", "RT": "부동산투자회사(리츠)", "SC": "선박투자회사",
    "IF": "사회간접자본투융자회사", "DR": "주식예탁증서", "EW": "ELW", "EF": "ETF", "SW": "신주인수권증권",
    "SR": "신주인수권증서", "BC": "수익증권", "FE": "해외ETF", "FS": "외국주권", "EN": "ETN",
}


def group_rows(store: Store) -> list[dict[str, Any]]:
    """증권 그룹별 종목 수에 그룹 이름을 붙인 목록."""
    return [{**row, "group_name": GROUP_NAMES.get(row["group_code"], "?")}
            for row in store.instruments.group_summary()]


def search_rows(store: Store, text: str, limit: int = 30) -> list[dict[str, Any]]:
    """종목명·코드 검색 결과에 수집 대상 여부를 붙인 목록."""
    targets: dict[str, list[str]] = {}
    for row in store.targets.list({"enabled": 1}):
        targets.setdefault(row["symbol"], []).append(row["source"])
    return [{**row, "group_name": GROUP_NAMES.get(row["group_code"], "?"),
             "target_sources": ",".join(sorted(targets.get(row["symbol"], [])))}
            for row in store.instruments.search(text, limit)]


@dataclass
class ProbeResult:
    """probe 결과. 시각은 KST 벽시계 'HH:MM'."""

    symbol: str
    day: dt.date
    daily_rows: int = 0                  # day 이전 30일(달력) 일봉 수
    daily_last: dt.date | None = None    # 그중 마지막 날짜
    minute_rows: int = 0                 # day 하루 분봉 수 (정규장 꽉 차면 381)
    minute_first: str = ""
    minute_last: str = ""
    minute_volume: int = 0               # day 하루 거래량 합 (주)
    instrument: dict[str, Any] = field(default_factory=dict)


def probe(client: KisRestClient, store: Store, symbol: str, day: dt.date, settings: MinuteSettings) -> ProbeResult:
    """그 종목의 KIS 일봉·분봉이 나오는지 확인한다. 아무것도 저장하지 않는다.

    입력: symbol, day (분봉을 확인할 날짜. 거래일이어야 의미가 있다), settings (분봉 시간대)
    출력: ProbeResult. instrument 는 마스터에 있으면 그 행 (없으면 빈 dict)
    """
    result = ProbeResult(symbol=symbol, day=day, instrument=store.instruments.get(symbol=symbol) or {})
    daily = fetch_daily(client, symbol, day - dt.timedelta(days=30), day, adjusted=True)
    result.daily_rows = len(daily)
    result.daily_last = daily["date"].iloc[-1] if len(daily) else None
    minutes = fetch_minute_day(client, symbol, day, settings.session_start, settings.session_end)
    result.minute_rows = len(minutes)
    if len(minutes):
        result.minute_first = minutes["ts"].iloc[0].strftime("%H:%M")
        result.minute_last = minutes["ts"].iloc[-1].strftime("%H:%M")
        result.minute_volume = int(minutes["volume"].sum())
    return result


# ----- 새 시세 TR 원 응답 확인 (2026-12-10: 지수·투자자 매매동향 수집 전 실측) -----

# 종류 → (경로, TR ID, 기본 코드). 코드: 지수는 업종코드(0001 KOSPI), 투자자는 종목코드
RAW_KINDS: dict[str, tuple[str, str, str]] = {
    "index_daily": (quotes.INDEX_DAILY_PATH, quotes.INDEX_DAILY_TR_ID, "0001"),
    "index_minute": (quotes.INDEX_MINUTE_PATH, quotes.INDEX_MINUTE_TR_ID, "0001"),
    "investor_daily": (quotes.INVESTOR_DAILY_PATH, quotes.INVESTOR_DAILY_TR_ID, "005930"),
    "investor_recent": (quotes.INVESTOR_RECENT_PATH, quotes.INVESTOR_RECENT_TR_ID, "005930"),
}


def raw_params(kind: str, code: str, start: dt.date, end: dt.date) -> dict[str, str]:
    """종류별 요청 값. 기간을 받지 않는 TR(지수 분봉, 최근 투자자)은 start·end 를 쓰지 않는다."""
    if kind == "index_daily":
        return {"FID_COND_MRKT_DIV_CODE": "U", "FID_INPUT_ISCD": code,      # U = 업종(지수)
                "FID_INPUT_DATE_1": start.strftime("%Y%m%d"), "FID_INPUT_DATE_2": end.strftime("%Y%m%d"),
                "FID_PERIOD_DIV_CODE": "D"}
    if kind == "index_minute":
        return {"FID_COND_MRKT_DIV_CODE": "U", "FID_ETC_CLS_CODE": "0", "FID_INPUT_ISCD": code,
                "FID_INPUT_HOUR_1": "60",              # 봉 간격 (초)
                "FID_PW_DATA_INCU_YN": "Y"}            # 과거 데이터 포함
    if kind == "investor_daily":
        return {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code, "FID_INPUT_DATE_1": end.strftime("%Y%m%d"),
                "FID_ORG_ADJ_PRC": "", "FID_ETC_CLS_CODE": ""}
    if kind == "investor_recent":
        return {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
    raise ValueError(f"모르는 종류입니다: {kind!r} (가능: {sorted(RAW_KINDS)})")


@dataclass
class RawProbe:
    """원 응답과 요약. sections: 응답의 output 이름 → (행 수, 첫 행 필드 이름, 날짜 최소·최대)."""

    kind: str
    tr_id: str
    params: dict[str, str]
    body: dict[str, Any]
    tr_cont: str
    sections: dict[str, tuple[int, list[str], str, str]] = field(default_factory=dict)


def raw_probe(client: KisRestClient, kind: str, code: str | None, start: dt.date, end: dt.date) -> RawProbe:
    """새 시세 TR 을 한 번 부르고 원 응답을 돌려준다. 아무것도 저장하지 않는다 (파일 저장은 부르는 쪽).

    날짜 최소·최대는 행의 stck_bsop_date 로 센다 (그 TR 이 과거를 얼마나 주는지 보려는 것).
    """
    if kind not in RAW_KINDS:
        raise ValueError(f"모르는 종류입니다: {kind!r} (가능: {sorted(RAW_KINDS)})")
    path, tr_id, default_code = RAW_KINDS[kind]
    params = raw_params(kind, code or default_code, start, end)
    response = client.get(path, tr_id, params)
    result = RawProbe(kind=kind, tr_id=tr_id, params=params, body=response.body, tr_cont=response.tr_cont)
    for name, value in response.body.items():
        rows = value if isinstance(value, list) else [value] if isinstance(value, dict) else None
        if rows is None:
            continue
        dates = sorted(str(row["stck_bsop_date"]) for row in rows if isinstance(row, dict) and row.get("stck_bsop_date"))
        fields = list(rows[0]) if rows and isinstance(rows[0], dict) else []
        result.sections[name] = (len(rows), fields, dates[0] if dates else "", dates[-1] if dates else "")
    return result
