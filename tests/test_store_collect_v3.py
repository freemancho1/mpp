"""마이그레이션 3단계: 지수 일봉, 투자자 매매동향, collect_log 종류 추가."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from mps.store import Store, StoreError, open_store
from mps.store.db import Database
from mps.store.merge import merge_collected
from mps.store.migrations import MIGRATIONS

DAY = dt.date(2026, 12, 9)


def index_frame(close: int) -> pd.DataFrame:
    return pd.DataFrame([{"index_code": "0001", "date": DAY, "open": 524131, "high": 530976, "low": 522781,
                          "close": close, "volume": 202_342_000, "value": 12_688_208_000_000}])


def investor_frame(frgn_qty: int) -> pd.DataFrame:
    return pd.DataFrame([{"symbol": "005930", "date": DAY, "frgn_qty": frgn_qty, "orgn_qty": -1_732_537,
                          "prsn_qty": 2_287_148, "frgn_value": -125_193_000_000, "orgn_value": -316_035_000_000,
                          "prsn_value": 416_926_000_000, "extra": {"fund_ntby_qty": -100}}])


def test_migration_3_keeps_existing_collect_log_rows(tmp_path: Path) -> None:
    path = tmp_path / "v2.sqlite3"
    # 2단계까지만 적용한 DB (오늘 아침까지의 실제 DB 모양)
    old = Database(path, migrations=MIGRATIONS[:2])
    old.execute("INSERT INTO collect_log (dataset, symbol, date, status, rows, message, checked_at) "
                "VALUES ('minute', '005930', '2026-12-09', 'ok', 381, '', 1)")
    with pytest.raises(StoreError):
        # 2단계 DB 는 새 종류를 받지 않는다 (CHECK)
        old.execute("INSERT INTO collect_log (dataset, symbol, date, status, checked_at) "
                    "VALUES ('investor', '005930', '2026-12-09', 'ok', 1)")
    old.close()
    with open_store(path) as store:
        assert store.db.schema_version == 3
        assert store.collect_log.get(dataset="minute", symbol="005930", date="2026-12-09")["rows"] == 381
        store.collect_log.record("investor", "005930", DAY, "ok", rows=30)
        store.collect_log.record("index_daily", "0001", DAY, "empty")
        assert store.collect_log.latest_ok_date("investor", "005930") == DAY
        # 옮긴 뒤에도 날짜 색인이 있다
        indexes = {row["name"] for row in store.db.query("PRAGMA index_list(collect_log)")}
        assert "collect_log_date" in indexes


def test_index_daily_round_trip_in_points(store: Store) -> None:
    store.index_daily_bars.upsert_frame(index_frame(526088))
    frame = store.index_daily_bars.read_frame(["0001"], start=DAY, end=DAY)
    assert frame.iloc[0]["close"] == pytest.approx(5260.88)
    assert frame.iloc[0]["date"] == DAY and frame.iloc[0]["value"] == 12_688_208_000_000
    assert store.index_daily_bars.read_frame(["1001"]).empty
    assert store.index_daily_bars.span() == [{"index_code": "0001", "count": 1, "first": "2026-12-09",
                                              "last": "2026-12-09"}]


def test_investor_round_trip_with_extra(store: Store) -> None:
    store.investor_daily.upsert_frame(investor_frame(-687_747))
    frame = store.investor_daily.read_frame(["005930"], end=DAY)
    row = frame.iloc[0]
    assert row["frgn_qty"] == -687_747 and row["prsn_value"] == 416_926_000_000
    assert row["extra"] == {"fund_ntby_qty": -100}
    assert store.investor_daily.span()["symbols"] == 1


def test_merge_takes_newer_index_and_investor_rows(tmp_path: Path) -> None:
    home_path = tmp_path / "home.sqlite3"
    with open_store(tmp_path / "main.sqlite3") as main:
        main.index_daily_bars.upsert_frame(index_frame(100))
        main.investor_daily.upsert_frame(investor_frame(1))
        # 집 PC 가 나중에 받았다 (fetched_at 이 더 크다)
        with open_store(home_path) as home:
            home.index_daily_bars.upsert_frame(index_frame(526088))
            home.investor_daily.upsert_frame(investor_frame(-687_747))
        counts = merge_collected(main, home_path)
        assert counts["index_daily_bars"] == 1 and counts["investor_daily"] == 1
        assert main.index_daily_bars.read_frame().iloc[0]["close"] == pytest.approx(5260.88)
        assert main.investor_daily.read_frame().iloc[0]["frgn_qty"] == -687_747
