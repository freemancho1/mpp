"""수집 대상 탐색: 마스터에 어떤 종류가 있는지 보고, KIS 데이터가 나오는지 확인한다.

쓰는 흐름 (scripts/collect.py catalog / targets)
1. catalog groups       : 증권 그룹별 종목 수 (주권·ETF·ETN·리츠 …)        → DB 만 읽음
2. catalog search 이름   : 종목 찾기                                           → DB 만 읽음
3. catalog probe 코드    : 그 종목 일봉·분봉이 KIS 에서 나오는지 확인 (저장 안 함) → KIS 호출 약 5~7번
4. targets add 코드      : 학습에 도움이 될 것 같으면 수집 대상(manual)에 넣는다
다음 minute 실행부터 그 종목 분봉도 받는다. 일봉은 daily 실행 때 함께 받는다.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

from mps.collect.minute import MinuteSettings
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
