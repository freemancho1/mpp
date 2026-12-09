"""collect/ 단계별 실행: master → daily → universe → minute, catalog probe.

가짜 KIS(tests/kis_fake.py)와 메모리 DB 로 돌린다.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from mps.collect import catalog
from mps.collect.daily import daily_symbols, load_daily_settings, plan_daily, run_daily
from mps.collect.master import collect_master
from mps.collect.minute import load_minute_settings, plan_minute, run_minute, trading_days
from mps.collect.runtime import (
    STOP_BLACKOUT,
    STOP_DONE,
    STOP_ERRORS,
    STOP_NETWORK,
    in_blackout,
    last_complete_day,
)
from mps.collect.universe import UniverseSettings, build_universe, month_first_days, select_month
from mps.common.timeutil import kst
from mps.kis.master import MasterSource
from mps.store import Store
from tests.kis_fake import FIXTURE_DAY, FakeKis, daily_row, fixture_minute_rows, kis_error, make_client
from tests.test_kis_master import master_zip

MINUTE = load_minute_settings()
DAILY = load_daily_settings()
D1, D2, D3 = dt.date(2026, 10, 19), dt.date(2026, 10, 20), dt.date(2026, 10, 21)


def at(day: dt.date, hour: int, minute: int = 0) -> dt.datetime:
    return kst(day, dt.time(hour, minute))


# ----- 실행 공통 -----

def test_blackout_and_last_complete_day() -> None:
    start, end = MINUTE.blackout_start, MINUTE.blackout_end
    assert in_blackout(at(D2, 10), start, end)               # 화요일 장중
    assert not in_blackout(at(D2, 16), start, end)
    assert not in_blackout(at(dt.date(2026, 10, 24), 10), start, end)   # 토요일
    assert last_complete_day(at(D2, 15, 39), end) == D1
    assert last_complete_day(at(D2, 15, 40), end) == D2


# ----- 1. master -----

def test_collect_master_upserts_instruments(store: Store) -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=master_zip())))
    counts = collect_master(store, [MasterSource("KOSPI", "https://example.invalid/k.zip", "kospi")], D3, http)
    assert counts == {"KOSPI": 7}
    samsung = store.instruments.get(symbol="005930")
    assert samsung["is_kospi200"] == 1 and samsung["listed_date"] == "1975-06-11" and samsung["group_code"] == "ST"
    assert json.loads(samsung["extra_json"])["isin"] == "KR7005930003"
    assert store.instruments.get(symbol="005935")["is_preferred"] == 1
    assert store.instruments.get(symbol="069500")["group_code"] == "EF"
    # 다시 받아도 같은 종목은 교체될 뿐 늘지 않는다
    collect_master(store, [MasterSource("KOSPI", "https://example.invalid/k.zip", "kospi")], D3, http)
    assert store.instruments.count() == 7


# ----- 2. daily -----

def _seed_instruments(store: Store) -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=master_zip())))
    collect_master(store, [MasterSource("KOSPI", "https://example.invalid/k.zip", "kospi")], D3, http)


def test_daily_symbols_targets_first_then_market_cap(store: Store) -> None:
    _seed_instruments(store)
    store.targets.add("069500", "context")
    symbols = daily_symbols(store, ["ST"])
    assert symbols[:4] == ["069500", "005930", "000660", "005935"]   # 맥락 → 시가총액 순
    assert "Q500067" not in symbols                                  # ETN 은 대상에 없으면 받지 않는다


def test_daily_run_saves_and_resumes(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    fake.daily["005930"] = [daily_row(D1, 100, 1000), daily_row(D2, 101, 2000)]
    client = make_client(tmp_path, fake)
    result = run_daily(client, store, ["005930", "000660"], D1, D2, DAILY, max_consecutive_errors=5)
    assert (result.saved, result.empty, result.stopped) == (1, 1, STOP_DONE)
    assert list(store.daily_bars.read_frame(["005930"])["close"]) == [100, 101]
    # 같은 끝 날짜로 다시 계획하면 할 일이 없다. 끝 날짜가 늘면 다시 받는다
    assert plan_daily(store, ["005930", "000660"], D2) == []
    assert plan_daily(store, ["005930", "000660"], D3) == ["005930", "000660"]
    # 기간을 앞으로 늘리면(lookback_days 증가) 같은 끝 날짜라도 일봉이 있는 종목은 다시 받는다
    assert plan_daily(store, ["005930", "000660"], D2, start=D1) == []
    assert plan_daily(store, ["005930", "000660"], D2, start=D1 - dt.timedelta(days=60)) == ["005930"]
    assert store.daily_bars.first_dates(["005930", "000660"]) == {"005930": D1}


def test_daily_error_is_recorded_and_network_stops(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    fake.fail[("000660", None)] = kis_error()
    result = run_daily(make_client(tmp_path, fake), store, ["000660", "005930"], D1, D2, DAILY, 5)
    assert result.errors == 1 and result.stopped == STOP_DONE
    assert store.collect_log.get(dataset="daily", symbol="000660", date="2026-10-20")["status"] == "error"
    assert plan_daily(store, ["000660", "005930"], D2) == ["000660"]   # 오류는 다시 시도한다

    def broken(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return fake(request)
        raise httpx.ConnectError("끊김")
    result = run_daily(make_client(tmp_path / "b", broken), store, ["000660"], D1, D2, DAILY, 5)
    assert result.stopped == STOP_NETWORK


def test_daily_stops_after_consecutive_errors(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    for symbol in ("000001", "000002", "000003"):
        fake.fail[(symbol, None)] = kis_error()
    result = run_daily(make_client(tmp_path, fake), store, ["000001", "000002", "000003"], D1, D2, DAILY, 2)
    assert result.stopped == STOP_ERRORS and result.errors == 2


# ----- 3. universe -----

SETTINGS = UniverseSettings(groups=("ST",), top_n=2, window_days=2, min_history_days=3, min_price=1000,
                            exclude_preferred=False, context_symbols=("069500",))


def _daily_frame(values: dict[str, list[int]], days: list[dt.date], close: int = 5000) -> pd.DataFrame:
    rows = [{"symbol": symbol, "date": day, "open": close, "high": close, "low": close, "close": close,
             "volume": 1, "value": value}
            for symbol, series in values.items() for day, value in zip(days, series)]
    return pd.DataFrame(rows)


def test_month_first_days_ignores_mid_month_start() -> None:
    days = [dt.date(2026, 9, 30), dt.date(2026, 10, 1), dt.date(2026, 10, 15), dt.date(2026, 11, 2)]
    assert month_first_days(days, dt.date(2026, 10, 15), dt.date(2026, 11, 30)) == [dt.date(2026, 11, 2)]


def test_select_month_ranks_by_recent_average_and_filters() -> None:
    days = [dt.date(2026, 9, 24), dt.date(2026, 9, 25), dt.date(2026, 9, 28), dt.date(2026, 9, 29)]
    daily = _daily_frame({"A00001": [1, 1, 10, 10], "B00002": [50, 50, 5, 5], "C00003": [0, 0, 7, 7]}, days)
    daily = pd.concat([daily, _daily_frame({"D00004": [99, 99]}, days[2:])])      # 기록 2일 → 제외
    cheap = _daily_frame({"E00005": [999, 999, 999, 999]}, days, close=500)       # 저가주 → 제외
    members = select_month(pd.concat([daily, cheap]), dt.date(2026, 10, 1), SETTINGS)
    # 직전 2일 평균: A 10, C 7, B 5
    assert list(members["symbol"]) == ["A00001", "C00003"]
    assert list(members["rank"]) == [1, 2] and list(members["avg_value"]) == [10, 7]


def test_select_month_has_no_lookahead() -> None:
    """미래 정보 누출 검사: 그 달 첫 거래일 당일·이후 일봉을 아무리 바꿔도 결과가 같아야 한다."""
    days = [dt.date(2026, 9, 24) + dt.timedelta(days=i) for i in range(10)]
    month_start = dt.date(2026, 10, 1)
    base = _daily_frame({"A00001": [5] * 10, "B00002": [3] * 10, "C00003": [1] * 10}, days)
    before = select_month(base, month_start, SETTINGS)
    altered = base.copy()
    future = altered["date"] >= month_start
    altered.loc[future & (altered["symbol"] == "C00003"), "value"] = 10**12
    altered.loc[future, "close"] = 1
    pd.testing.assert_frame_equal(before, select_month(altered, month_start, SETTINGS))


def test_build_universe_syncs_targets(store: Store) -> None:
    _seed_instruments(store)
    days = [dt.date(2026, 9, 24), dt.date(2026, 9, 25), dt.date(2026, 9, 28), dt.date(2026, 10, 1)]
    frame = _daily_frame({"005930": [9, 9, 9, 9], "000660": [8, 8, 8, 8], "005935": [1, 1, 1, 1]}, days)
    store.daily_bars.upsert_frame(frame, adjusted=True)
    result = build_universe(store, SETTINGS, dt.date(2026, 10, 1), dt.date(2026, 10, 31))
    assert result == {"months": 1, "union": 2, "disabled": 0}
    assert list(store.universe.members(dt.date(2026, 10, 1))["symbol"]) == ["005930", "000660"]
    assert store.targets.active_symbols() == ["069500", "000660", "005930"]


# ----- 4. minute -----

def test_plan_minute_order_and_skips(store: Store) -> None:
    store.collect_log.record("minute", "005930", D1, "empty")      # D1 = 조회 범위 밖
    store.collect_log.record("minute", "000660", D2, "ok", rows=381)
    store.collect_log.record("minute", "069500", D2, "error")      # 오류는 다시
    tasks = plan_minute(store, ["069500", "000660"], [D3, D2, D1], "005930")
    assert tasks == [(D2, "005930"), (D2, "069500"), (D3, "005930"), (D3, "069500"), (D3, "000660")]


def test_run_minute_saves_atomically_and_resumes(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    fake.minute[("005930", D2)] = fixture_minute_rows(D2)
    fake.minute[("069500", D2)] = fixture_minute_rows(D2)
    client = make_client(tmp_path, fake)
    tasks = plan_minute(store, ["069500"], [D2], "005930")
    result = run_minute(client, store, tasks, MINUTE, now=lambda: at(D2, 18))
    assert (result.saved, result.stopped) == (2, STOP_DONE)
    assert len(store.minute_bars.read_frame(["069500"], D2, D2)) == 381
    assert store.collect_log.get(dataset="minute", symbol="069500", date="2026-10-20")["rows"] == 381
    assert plan_minute(store, ["069500"], [D2], "005930") == []


def test_run_minute_skips_day_when_calendar_symbol_empty(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()   # 아무 분봉도 없다 = 조회 범위 밖
    tasks = plan_minute(store, ["069500", "000660"], [D1], "005930")
    result = run_minute(make_client(tmp_path, fake), store, tasks, MINUTE, now=lambda: at(D2, 18))
    assert result.empty == 1 and fake.count("minute") == 1   # 기준 종목만 묻고 그날은 건너뛴다
    assert plan_minute(store, ["069500", "000660"], [D1], "005930") == []


def test_run_minute_stops_in_blackout(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    result = run_minute(make_client(tmp_path, fake), store, [(D1, "005930")], MINUTE, now=lambda: at(D2, 10))
    assert result.stopped == STOP_BLACKOUT and fake.count("minute") == 0
    result = run_minute(make_client(tmp_path, fake), store, [(D1, "005930")], MINUTE, now=lambda: at(D2, 10),
                        ignore_blackout=True)
    assert result.stopped == STOP_DONE


def test_trading_days_fetches_calendar_daily_when_missing(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    fake.daily["005930"] = [daily_row(day, 100, 1) for day in (D1, D2, D3)]
    client = make_client(tmp_path, fake)
    assert trading_days(None, store, "005930", D1, D3) == []          # --dry-run: KIS 를 부르지 않는다
    assert trading_days(client, store, "005930", D1, D3) == [D1, D2, D3]
    calls = fake.count("daily")
    assert trading_days(client, store, "005930", D1, D3) == [D1, D2, D3]
    assert fake.count("daily") == calls                                # DB 에 있으면 다시 받지 않는다


# ----- catalog -----

def test_catalog_groups_and_search(store: Store) -> None:
    _seed_instruments(store)
    store.targets.add("005930", "manual")
    groups = {row["group_code"]: row for row in catalog.group_rows(store)}
    assert groups["ST"]["total"] == 5 and groups["EF"]["group_name"] == "ETF"
    found = catalog.search_rows(store, "삼성전자")
    assert [(row["symbol"], row["target_sources"]) for row in found] == [("005930", "manual"), ("005935", "")]


def test_probe_reports_without_saving(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    fake.minute[("069500", FIXTURE_DAY)] = fixture_minute_rows()
    fake.daily["069500"] = [daily_row(FIXTURE_DAY, 86755, 10**9)]
    result = catalog.probe(make_client(tmp_path, fake), store, "069500", FIXTURE_DAY, MINUTE)
    assert (result.minute_rows, result.minute_first, result.minute_last) == (381, "09:00", "15:30")
    assert result.daily_rows == 1 and result.daily_last == FIXTURE_DAY
    assert store.minute_bars.count() == 0 and store.daily_bars.count() == 0 and store.collect_log.count() == 0


@pytest.mark.parametrize("symbol", ["005930"])
def test_minute_dates_are_kst(tmp_path: Path, store: Store, symbol: str) -> None:
    """저장된 분봉의 날짜 컬럼이 KST 날짜인지 (09:00 KST = 00:00 UTC 경계)."""
    fake = FakeKis()
    fake.minute[(symbol, D2)] = fixture_minute_rows(D2)
    run_minute(make_client(tmp_path, fake), store, [(D2, symbol)], MINUTE, now=lambda: at(D2, 18))
    assert store.minute_bars.saved_symbols(D2) == {symbol}
    assert store.minute_bars.saved_symbols(D1) == set()
