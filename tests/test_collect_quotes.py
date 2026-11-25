"""collect/quotes.py: KIS 일봉·분봉 응답 해석과 페이지 넘김."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from mps.collect.quotes import QuoteFormatError, fetch_daily, fetch_minute_day, parse_daily_rows, parse_minute_rows
from mps.common.timeutil import kst
from tests.kis_fake import FIXTURE_DAY, FakeKis, daily_row, fixture_minute_rows, make_client

START, END = dt.time(9, 0), dt.time(15, 30)


def test_parse_fixture_full_day() -> None:
    frame = parse_minute_rows(fixture_minute_rows(), "005930", FIXTURE_DAY, START, END)
    assert len(frame) == 381
    assert frame["ts"].iloc[0] == pd.Timestamp(kst(FIXTURE_DAY, START))
    assert frame["ts"].iloc[-1] == pd.Timestamp(kst(FIXTURE_DAY, END))
    assert str(frame["ts"].dt.tz) == "Asia/Seoul" and frame["ts"].is_monotonic_increasing


def test_parse_drops_other_days_after_hours_and_duplicates() -> None:
    rows = fixture_minute_rows()
    extra = [dict(rows[0], stck_bsop_date="20261016"),          # 다른 날짜 (휴장일 요청 때 직전 거래일)
             dict(rows[0], stck_cntg_hour="153100"),            # 정규장 밖
             dict(rows[0])]                                     # 중복
    frame = parse_minute_rows(rows + extra, "005930", FIXTURE_DAY, START, END)
    assert len(frame) == 381


def test_parse_rejects_impossible_bar() -> None:
    row = dict(fixture_minute_rows()[0], stck_hgpr="100", stck_lwpr="200")
    with pytest.raises(QuoteFormatError):
        parse_minute_rows([row], "005930", FIXTURE_DAY, START, END)


def test_fetch_minute_day_pages_backwards(tmp_path: Path) -> None:
    fake = FakeKis()
    fake.minute[("005930", FIXTURE_DAY)] = fixture_minute_rows()
    frame = fetch_minute_day(make_client(tmp_path, fake), "005930", FIXTURE_DAY, START, END)
    assert len(frame) == 381
    assert fake.count("minute") == 4   # 381 = 120 + 120 + 120 + 21


def test_fetch_minute_day_empty(tmp_path: Path) -> None:
    frame = fetch_minute_day(make_client(tmp_path, FakeKis()), "005930", FIXTURE_DAY, START, END)
    assert frame.empty and str(frame["ts"].dtype) == "datetime64[ns, Asia/Seoul]"


def test_fetch_daily_pages_and_range(tmp_path: Path) -> None:
    fake = FakeKis()
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(250)]
    fake.daily["005930"] = [daily_row(day, 1000 + i, 10_000) for i, day in enumerate(days)]
    frame = fetch_daily(make_client(tmp_path, fake), "005930", days[0], days[-1], adjusted=True)
    assert len(frame) == 250 and list(frame["date"]) == days
    assert fake.count("daily") == 3   # 100 + 100 + 50


def test_parse_daily_filters_range() -> None:
    rows = [daily_row(dt.date(2026, 10, d), 100, 1) for d in (1, 2, 3)]
    frame = parse_daily_rows(rows, "005930", dt.date(2026, 10, 2), dt.date(2026, 10, 2))
    assert list(frame["date"]) == [dt.date(2026, 10, 2)]
