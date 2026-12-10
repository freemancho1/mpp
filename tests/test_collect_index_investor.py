"""지수 일봉·투자자 매매동향: 응답 해석(실측 fixture), 페이지 넘기기, 이어 받기, 끝 날짜 (2026-12-10 추가)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from mps.collect.index import plan_index, run_index
from mps.collect.investor import investor_end, plan_investor, run_investor
from mps.collect.quotes import (
    QuoteFormatError,
    fetch_index_daily,
    fetch_investor_daily,
    parse_index_daily_rows,
    parse_investor_rows,
    points_to_centi,
)
from mps.common.timeutil import kst
from mps.store import Store
from tests.kis_fake import INDEX_FIXTURE, INVESTOR_FIXTURE, FakeKis, index_row, investor_row, kis_error, make_client

DAY = dt.date(2026, 12, 9)
READY = dt.time(15, 40)


def weekdays(start: dt.date, end: dt.date) -> list[dt.date]:
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    return [day for day in days if day.weekday() < 5]


def test_points_to_centi_is_exact() -> None:
    assert points_to_centi("5260.88") == 526088       # float 로는 526087.99… 가 될 수 있다
    assert points_to_centi("1000") == 100000
    with pytest.raises(QuoteFormatError):
        points_to_centi("1.234")
    with pytest.raises(QuoteFormatError):
        points_to_centi("abc")


def test_parse_index_fixture_units() -> None:
    rows = json.loads(INDEX_FIXTURE.read_text(encoding="utf-8"))["output2"]
    frame = parse_index_daily_rows(rows, "0001", DAY, DAY)
    row = frame.iloc[0]
    # 실측 2026-12-09 KOSPI: 종가 5260.88, 거래량 202,342천주, 거래대금 12,688,208백만원
    assert (row["open"], row["high"], row["low"], row["close"]) == (524131, 530976, 522781, 526088)
    assert row["volume"] == 202_342_000 and row["value"] == 12_688_208_000_000
    assert len(frame) == 1     # 기간 밖 행은 버린다


def test_parse_investor_fixture_units() -> None:
    rows = json.loads(INVESTOR_FIXTURE.read_text(encoding="utf-8"))["output2"]
    frame = parse_investor_rows(rows, "005930", DAY, DAY)
    row = frame.iloc[0]
    # 실측 2026-12-09 005930: 외국인 -687,747주 / -125,193백만원 (≈ 수량 × 종가 182,400원)
    assert row["frgn_qty"] == -687_747 and row["frgn_value"] == -125_193_000_000
    assert abs(row["frgn_value"] - row["frgn_qty"] * 182_400) < 0.01 * abs(row["frgn_value"])
    assert row["prsn_qty"] == 2_287_148 and row["orgn_qty"] == -1_732_537
    # 그 밖의 투자자 순매수는 extra 에, 매수·매도 원값은 버린다
    assert "fund_ntby_qty" in row["extra"] and "frgn_seln_vol" not in row["extra"]
    assert "frgn_ntby_qty" not in row["extra"]


def test_fetch_index_daily_pages_back_by_50(tmp_path: Path) -> None:
    fake = FakeKis()
    days = weekdays(dt.date(2026, 1, 1), DAY)
    fake.index_daily["0001"] = [index_row(day) for day in days]
    frame = fetch_index_daily(make_client(tmp_path, fake), "0001", days[0], DAY)
    assert list(frame["date"]) == days
    assert fake.count("index_daily") == len(days) // 50 + 1


def test_fetch_investor_pages_back_by_30_and_stops_at_start(tmp_path: Path) -> None:
    fake = FakeKis()
    days = weekdays(dt.date(2025, 1, 1), DAY)
    fake.investor["005930"] = [investor_row(day) for day in days]
    start = dt.date(2026, 6, 1)
    frame = fetch_investor_daily(make_client(tmp_path, fake), "005930", start, DAY)
    wanted = [day for day in days if day >= start]
    assert list(frame["date"]) == wanted
    # 시작일에 닿으면 더 묻지 않는다 (2025년까지 거슬러 가지 않는다)
    assert fake.count("investor") == -(-len(wanted) // 30)


def test_fetch_investor_short_history(tmp_path: Path) -> None:
    fake = FakeKis()
    days = weekdays(dt.date(2026, 11, 20), DAY)        # 상장한 지 얼마 안 된 종목
    fake.investor["0120G0"] = [investor_row(day) for day in days]
    frame = fetch_investor_daily(make_client(tmp_path, fake), "0120G0", dt.date(2025, 1, 1), DAY)
    assert len(frame) == len(days) and fake.count("investor") == 1


def test_run_index_and_investor_resume(tmp_path: Path, store: Store) -> None:
    fake = FakeKis()
    days = weekdays(dt.date(2026, 11, 1), DAY)
    for code in ("0001", "1001"):
        fake.index_daily[code] = [index_row(day) for day in days]
    fake.investor["005930"] = [investor_row(day) for day in days]
    fake.fail[("000660", None)] = kis_error()
    client = make_client(tmp_path, fake)

    result = run_index(client, store, ["0001", "1001"], days[0], DAY, max_consecutive_errors=5)
    assert result.saved == 2 and store.index_daily_bars.count() == 2 * len(days)
    assert plan_index(store, ["0001", "1001"], DAY) == []
    assert plan_index(store, ["0001"], DAY + dt.timedelta(days=1)) == ["0001"]

    result = run_investor(client, store, ["005930", "000660", "035420"], days[0], DAY, max_consecutive_errors=5)
    assert (result.saved, result.empty, result.errors) == (1, 1, 1)
    # 오류 난 종목만 다시 받는다
    assert plan_investor(store, ["005930", "000660", "035420"], DAY) == ["000660"]


@pytest.mark.parametrize(("now", "expected"), [
    (kst(dt.date(2026, 12, 10), dt.time(16, 0)), dt.date(2026, 12, 9)),   # 장 마감 뒤: 당일은 잠정치라 뺀다
    (kst(dt.date(2026, 12, 10), dt.time(9, 0)), dt.date(2026, 12, 9)),    # 장중: 어제까지
    (kst(dt.date(2026, 12, 13), dt.time(10, 0)), dt.date(2026, 12, 12)),  # 일요일 오전: 토요일까지 (금요일 값 확정)
])
def test_investor_end_skips_today(now: dt.datetime, expected: dt.date) -> None:
    assert investor_end(now, READY) == expected
