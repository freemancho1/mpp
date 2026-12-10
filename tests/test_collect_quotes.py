"""collect/quotes.py: KIS 일봉·분봉 응답 해석과 페이지 넘김."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

import re

from mps.collect.quotes import (
    DAILY_TR_ID,
    MINUTE_TR_ID,
    QUOTE_TR_IDS,
    QuoteFormatError,
    fetch_daily,
    fetch_minute_day,
    parse_daily_rows,
    parse_minute_rows,
    quote_client,
)
from mps.kis.rest import KisReadOnlyError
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


# ----- 시세 수집 클라이언트 (2026-12-08 결정: 시세는 실서버 조회 전용 가능) -----

def _enable_calls(config_dir: Path) -> None:
    kis_yaml = config_dir / "kis.yaml"
    text = kis_yaml.read_text(encoding="utf-8")
    kis_yaml.write_text(re.sub(r"^calls_enabled: .*$", "calls_enabled: true", text, flags=re.M), encoding="utf-8")


def test_quote_tr_ids_are_quote_trs_only() -> None:
    assert {MINUTE_TR_ID, DAILY_TR_ID} <= QUOTE_TR_IDS
    # 시세 조회 TR 은 모두 FH 로 시작한다. 주문(TTTC/VTTC …)·계좌 조회 TR 이 섞이지 않았는지 본다
    assert all(tr_id.startswith("FH") for tr_id in QUOTE_TR_IDS)
    assert len(QUOTE_TR_IDS) == 6


@pytest.mark.parametrize("server", ["PAPER", "LIVE"])
def test_quote_client_is_read_only_without_account(config_dir: Path, tmp_path: Path, server: str) -> None:
    """수집 클라이언트는 어느 서버든 조회 전용이고 계좌를 들고 있지 않다. 만들기만 하고 부르지 않는다."""
    _enable_calls(config_dir)
    env = tmp_path / ".env"
    env.write_text(f"QUOTE_SERVER={server}\nKIS_APP_KEY=PK\nKIS_APP_SECRET=PS\nKIS_ACCOUNT_NO=50123456\n"
                   "KIS_QUOTE_APP_KEY=LK\nKIS_QUOTE_APP_SECRET=LS\n", encoding="utf-8")
    with quote_client(config_dir, env, environ={}) as client:
        assert client.read_only and client.settings.mode == server.lower()
        assert client.credentials.account_no == ""
        assert client.credentials.app_key == ("LK" if server == "LIVE" else "PK")
        with pytest.raises(KisReadOnlyError):
            client.post("/uapi/domestic-stock/v1/trading/order-cash", DAILY_TR_ID, {})
        assert client.calls == 0
