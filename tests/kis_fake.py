"""수집 테스트용 가짜 KIS 서버. 실제 KIS 는 부르지 않는다 (CLAUDE.md 7절).

- 토큰 발급, 일봉(FHKST03010100), 일별 분봉(FHKST03010230), 지수 일봉(FHKUP03500100),
  투자자 매매동향(FHPTJ04160001) 경로를 흉내 낸다
- 분봉: 2026-10-21 모의 서버에서 받은 005930 2026-10-20 실제 응답(fixtures/kis)을 기본으로 쓴다
- 페이지 규칙은 실제 KIS 와 같게: 분봉은 요청 시각 이전 최근 120개, 일봉은 기간 끝에서 최근 100개,
  지수 일봉은 기간 끝에서 최근 50개, 투자자는 기준일부터 거꾸로 30개 (2026-12-10 실측)
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from mps.collect.quotes import (
    DAILY_PAGE_SIZE,
    DAILY_PATH,
    INDEX_DAILY_PAGE_SIZE,
    INDEX_DAILY_PATH,
    INVESTOR_DAILY_PATH,
    INVESTOR_PAGE_SIZE,
    MINUTE_PAGE_SIZE,
    MINUTE_PATH,
)
from mps.kis.rest import KisRestClient
from tests.test_kis_rest import FakeTime, _client, _token_response

FIXTURE = Path(__file__).parent / "fixtures" / "kis" / "minute_005930_20261020.json"
FIXTURE_DAY = dt.date(2026, 10, 20)


def fixture_minute_rows(day: dt.date = FIXTURE_DAY) -> list[dict[str, Any]]:
    """fixture 분봉 381개 행. day 를 주면 날짜를 그 날로 바꾼다."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    rows = [row for page in data["pages"].values() for row in page]
    ymd = day.strftime("%Y%m%d")
    return [dict(row, stck_bsop_date=ymd) for row in rows]


def daily_row(day: dt.date, close: int, value: int, volume: int = 1000) -> dict[str, str]:
    """KIS 일봉 응답 행 하나 (시가=고가=저가=종가)."""
    return {"stck_bsop_date": day.strftime("%Y%m%d"), "stck_oprc": str(close), "stck_hgpr": str(close),
            "stck_lwpr": str(close), "stck_clpr": str(close), "acml_vol": str(volume), "acml_tr_pbmn": str(value)}


INDEX_FIXTURE = Path(__file__).parent / "fixtures" / "kis" / "index_daily_0001_20261209.json"
INVESTOR_FIXTURE = Path(__file__).parent / "fixtures" / "kis" / "investor_daily_005930_20261209.json"


def index_row(day: dt.date, close: str = "2500.00") -> dict[str, str]:
    """KIS 지수 일봉 응답 행 하나 (실측 fixture 첫 행의 모양, 시가=고가=저가=종가)."""
    row = dict(json.loads(INDEX_FIXTURE.read_text(encoding="utf-8"))["output2"][0])
    row.update(stck_bsop_date=day.strftime("%Y%m%d"), bstp_nmix_prpr=close, bstp_nmix_oprc=close,
               bstp_nmix_hgpr=close, bstp_nmix_lwpr=close)
    return row


def investor_row(day: dt.date, frgn_qty: int = 100) -> dict[str, str]:
    """KIS 투자자 매매동향 응답 행 하나 (실측 fixture 첫 행의 모양)."""
    row = dict(json.loads(INVESTOR_FIXTURE.read_text(encoding="utf-8"))["output2"][0])
    row.update(stck_bsop_date=day.strftime("%Y%m%d"), frgn_ntby_qty=str(frgn_qty))
    return row


def ok(output2: list[dict[str, Any]]) -> httpx.Response:
    return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "MCA00000", "msg1": "정상처리 되었습니다.",
                                     "output1": {}, "output2": output2})


class FakeKis:
    """가짜 KIS. minute[(종목, 날짜)] = 분봉 행, daily[종목] = 일봉 행. 없으면 빈 응답.

    fail[(종목, 날짜 또는 None)] = 그 요청에 돌려줄 응답 (오류 흉내). calls 에 (경로 종류, 종목, 날짜) 를 남긴다.
    """

    def __init__(self) -> None:
        self.minute: dict[tuple[str, dt.date], list[dict[str, Any]]] = {}
        self.daily: dict[str, list[dict[str, str]]] = {}
        self.index_daily: dict[str, list[dict[str, str]]] = {}
        self.investor: dict[str, list[dict[str, str]]] = {}
        self.fail: dict[tuple[str, dt.date | None], httpx.Response] = {}
        self.calls: list[tuple[str, str, str]] = []
        # 그 밖의 경로 → 돌려줄 output2 행 (catalog raw 처럼 요청 값을 해석하지 않는 확인용)
        self.raw: dict[str, list[dict[str, Any]]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if path == "/oauth2/tokenP":
            return _token_response()
        if path == MINUTE_PATH:
            return self._minute(params)
        if path == DAILY_PATH:
            return self._daily(params)
        if path == INDEX_DAILY_PATH:
            code, low, high = params["FID_INPUT_ISCD"], params["FID_INPUT_DATE_1"], params["FID_INPUT_DATE_2"]
            self.calls.append(("index_daily", code, high))
            rows = sorted((row for row in self.index_daily.get(code, []) if low <= row["stck_bsop_date"] <= high),
                          key=lambda row: row["stck_bsop_date"], reverse=True)[:INDEX_DAILY_PAGE_SIZE]
            return ok(rows)
        if path == INVESTOR_DAILY_PATH:
            symbol, high = params["FID_INPUT_ISCD"], params["FID_INPUT_DATE_1"]
            self.calls.append(("investor", symbol, high))
            if (symbol, None) in self.fail:
                return self.fail[(symbol, None)]
            rows = sorted((row for row in self.investor.get(symbol, []) if row["stck_bsop_date"] <= high),
                          key=lambda row: row["stck_bsop_date"], reverse=True)[:INVESTOR_PAGE_SIZE]
            return ok(rows)
        if path in self.raw:
            self.calls.append(("raw", params.get("FID_INPUT_ISCD", ""), path))
            return ok(self.raw[path])
        raise AssertionError(f"모르는 경로: {path}")

    def _minute(self, params: httpx.QueryParams) -> httpx.Response:
        symbol, ymd, hour = params["FID_INPUT_ISCD"], params["FID_INPUT_DATE_1"], params["FID_INPUT_HOUR_1"]
        day = dt.datetime.strptime(ymd, "%Y%m%d").date()
        self.calls.append(("minute", symbol, ymd))
        if (symbol, day) in self.fail:
            return self.fail[(symbol, day)]
        rows = self.minute.get((symbol, day), [])
        page = sorted((row for row in rows if row["stck_cntg_hour"] <= hour),
                      key=lambda row: row["stck_cntg_hour"], reverse=True)[:MINUTE_PAGE_SIZE]
        return ok(page)

    def _daily(self, params: httpx.QueryParams) -> httpx.Response:
        symbol, low, high = params["FID_INPUT_ISCD"], params["FID_INPUT_DATE_1"], params["FID_INPUT_DATE_2"]
        self.calls.append(("daily", symbol, high))
        if (symbol, None) in self.fail:
            return self.fail[(symbol, None)]
        rows = sorted((row for row in self.daily.get(symbol, []) if low <= row["stck_bsop_date"] <= high),
                      key=lambda row: row["stck_bsop_date"], reverse=True)[:DAILY_PAGE_SIZE]
        return ok(rows)

    def count(self, kind: str) -> int:
        return sum(1 for call in self.calls if call[0] == kind)


def make_client(tmp_path: Path, fake: FakeKis) -> KisRestClient:
    """가짜 서버에 붙은 KisRestClient (가상 시계라 호출 간격 대기도 실제로 자지 않는다)."""
    return _client(tmp_path, fake, FakeTime())


def kis_error(code: str = "EGW00000", message: str = "업무 오류") -> httpx.Response:
    """재시도하지 않는 KIS 업무 오류 응답."""
    return httpx.Response(200, json={"rt_cd": "1", "msg_cd": code, "msg1": message})
