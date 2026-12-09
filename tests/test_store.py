"""store/: DB 마이그레이션, 공통 CRUD, 테이블별 저장소."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from mps.common.timeutil import KST, NaiveDatetimeError, kst
from mps.store import MEMORY, Database, Store, StoreError, open_store
from mps.store.base import date_to_db, ts_series_from_db, ts_series_to_db
from mps.store.migrations import MIGRATIONS, Migration

DAY = dt.date(2026, 10, 20)


# ----- DB·마이그레이션 -----

def test_open_store_creates_file_and_applies_migrations(_isolate_data_root: Path) -> None:
    with open_store() as store:
        assert store.db.schema_version == MIGRATIONS[-1].version
    assert (_isolate_data_root / "db" / "mpp.sqlite3").is_file()
    # 다시 열어도 이미 적용한 단계는 건너뛴다
    with open_store() as store:
        assert store.db.migrate() == []


def test_migration_failure_rolls_back_whole_step() -> None:
    broken = (*MIGRATIONS, Migration(len(MIGRATIONS) + 1, "test", "깨진 단계",
                                     "CREATE TABLE ok_table (a INTEGER);\nCREATE TABLE broken (;\n"))
    db = Database(MEMORY, migrations=MIGRATIONS)
    db._migrations = broken
    with pytest.raises(Exception):
        db.migrate()
    # 깨진 단계의 앞 문장(ok_table)도 남지 않고 버전도 그대로다
    assert db.schema_version == MIGRATIONS[-1].version
    assert db.query_value("SELECT COUNT(*) FROM sqlite_master WHERE name = 'ok_table'") == 0


def test_migration_versions_must_be_contiguous() -> None:
    with pytest.raises(StoreError):
        Database(MEMORY, migrations=(Migration(2, "x", "건너뜀", "SELECT 1;"),))


def test_newer_db_than_code_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.sqlite3"
    with Database(path) as db:
        db.execute(f"PRAGMA user_version = {db.latest_version + 1}")
    with pytest.raises(StoreError):
        Database(path)


def test_transaction_rolls_back_on_error(store: Store) -> None:
    with pytest.raises(RuntimeError):
        with store.db.transaction():
            store.targets.add("005930", "manual")
            raise RuntimeError("중간 실패")
    assert store.targets.count() == 0


# ----- 공통 CRUD (Repository) -----

def test_crud_round_trip(store: Store) -> None:
    repo = store.targets
    repo.create({"symbol": "005930", "source": "manual", "enabled": 1, "note": "a", "created_at": 1, "updated_at": 1})
    assert repo.get(symbol="005930", source="manual")["note"] == "a"
    # 같은 키를 다시 create 하면 오류
    with pytest.raises(StoreError):
        repo.create({"symbol": "005930", "source": "manual", "enabled": 1, "note": "b",
                     "created_at": 1, "updated_at": 1})
    assert repo.update({"note": "b"}, symbol="005930", source="manual") is True
    assert repo.get(symbol="005930", source="manual")["note"] == "b"
    assert repo.update({"note": "c"}, symbol="000000", source="manual") is False
    assert repo.delete(symbol="005930", source="manual") is True
    assert repo.get(symbol="005930", source="manual") is None
    assert repo.delete(symbol="005930", source="manual") is False


def test_crud_rejects_unknown_columns_and_key_updates(store: Store) -> None:
    repo = store.targets
    with pytest.raises(ValueError):
        repo.list({"symbol; DROP TABLE collect_targets": "x"})
    with pytest.raises(ValueError):
        repo.update({"symbol": "000660"}, symbol="005930", source="manual")
    with pytest.raises(ValueError):
        repo.get(symbol="005930")   # 키 일부만


def test_list_filters_order_and_limit(store: Store) -> None:
    for symbol in ("000660", "005930", "035420"):
        store.targets.add(symbol, "manual")
    rows = store.targets.list({"symbol": ["005930", "035420"]}, order_by=["-symbol"], limit=1)
    assert [row["symbol"] for row in rows] == ["035420"]
    assert store.targets.list({"symbol": []}) == []
    assert store.targets.count({"source": "manual"}) == 3


def test_upsert_many_replaces_existing(store: Store) -> None:
    repo = store.collect_log
    repo.record("minute", "005930", DAY, "error", message="x")
    repo.record("minute", "005930", DAY, "ok", rows=381)
    rows = repo.list({"dataset": "minute"})
    assert len(rows) == 1 and rows[0]["status"] == "ok" and rows[0]["rows"] == 381


# ----- 저장값 변환 -----

def test_ts_series_conversion_requires_timezone() -> None:
    aware = pd.Series(pd.to_datetime(["2026-10-20 09:00"]).tz_localize(KST))
    ns = ts_series_to_db(aware)
    assert ts_series_from_db(ns).iloc[0] == aware.iloc[0]
    with pytest.raises(NaiveDatetimeError):
        ts_series_to_db(pd.Series(pd.to_datetime(["2026-10-20 09:00"])))


def test_date_to_db_rejects_datetime() -> None:
    with pytest.raises(TypeError):
        date_to_db(kst(DAY, dt.time(9, 0)))


# ----- 테이블별 저장소 -----

def _minute_frame(symbol: str, day: dt.date, closes: list[int]) -> pd.DataFrame:
    times = [kst(day, dt.time(9, minute)) for minute in range(len(closes))]
    return pd.DataFrame({
        "symbol": symbol, "ts": pd.Series(pd.to_datetime(times)).dt.tz_convert(KST),
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": [100] * len(closes), "acml_value": [1000 * (i + 1) for i in range(len(closes))],
    })


def test_minute_bars_round_trip_and_upsert(store: Store) -> None:
    repo = store.minute_bars
    repo.upsert_frame(_minute_frame("005930", DAY, [100, 101, 102]))
    repo.upsert_frame(_minute_frame("005930", DAY, [200, 201]))   # 앞 두 봉은 교체
    frame = repo.read_frame(["005930"], DAY, DAY)
    assert list(frame["close"]) == [200, 201, 102]
    assert frame["ts"].iloc[0] == pd.Timestamp(kst(DAY, dt.time(9, 0)))
    assert str(frame["ts"].dt.tz) == "Asia/Seoul"
    assert repo.saved_symbols(DAY) == {"005930"}
    assert repo.day_counts() == [(DAY, 1)]
    assert repo.delete_day("005930", DAY) == 3
    assert repo.read_frame(["005930"]).empty


def test_minute_bars_date_column_is_kst_date(store: Store) -> None:
    # 08:59 KST 봉은 UTC 로는 전날 23:59 지만 date 는 KST 날짜여야 한다
    frame = _minute_frame("005930", DAY, [100])
    frame["ts"] = pd.Series([pd.Timestamp(kst(DAY, dt.time(8, 59)))])
    store.minute_bars.upsert_frame(frame)
    assert store.minute_bars.saved_symbols(DAY) == {"005930"}


def test_daily_bars_round_trip(store: Store) -> None:
    frame = pd.DataFrame({"symbol": ["005930", "005930"], "date": [DAY, DAY + dt.timedelta(days=1)],
                          "open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [1, 2],
                          "volume": [10, 20], "value": [100, 200]})
    store.daily_bars.upsert_frame(frame, adjusted=True)
    read = store.daily_bars.read_frame(["005930"], start=DAY + dt.timedelta(days=1))
    assert list(read["close"]) == [2] and read["date"].iloc[0] == DAY + dt.timedelta(days=1)
    assert store.daily_bars.trading_days("005930") == [DAY, DAY + dt.timedelta(days=1)]


def test_targets_active_symbols_order_and_sync(store: Store) -> None:
    targets = store.targets
    targets.sync_source("universe", ["005930", "000660"])
    targets.add("069500", "context")
    targets.add("005930", "manual", note="겹쳐도 한 번만")
    assert targets.active_symbols() == ["069500", "005930", "000660"]
    # 종목군이 바뀌면 빠진 종목은 지우지 않고 끈다
    result = targets.sync_source("universe", ["005930"])
    assert result == {"enabled": 1, "disabled": 1}
    assert targets.get(symbol="000660", source="universe")["enabled"] == 0
    assert targets.active_symbols() == ["069500", "005930"]
    with pytest.raises(ValueError):
        targets.add("005930", "unknown")


def test_universe_replace_month(store: Store) -> None:
    month = dt.date(2026, 10, 1)
    members = pd.DataFrame({"symbol": ["005930", "000660"], "rank": [1, 2],
                            "avg_value": [10, 5], "last_close": [100, 50]})
    store.universe.replace_month(month, members)
    store.universe.replace_month(month, members.iloc[:1])   # 다시 계산하면 그 달 전체 교체
    assert list(store.universe.members(month)["symbol"]) == ["005930"]
    assert store.universe.months() == [month]
    assert store.universe.union_symbols() == ["005930"]


def test_instruments_search_and_summary(store: Store) -> None:
    base = {"market": "KOSPI", "is_preferred": 0, "is_kospi200": 1, "is_spac": 0, "is_managed": 0,
            "is_halted": 0, "listed_date": None, "base_price": None, "market_cap": None, "extra_json": "{}",
            "master_date": "2026-11-25", "updated_at": 1}
    store.instruments.upsert_many([
        {**base, "symbol": "005930", "name": "삼성전자", "group_code": "ST"},
        {**base, "symbol": "005935", "name": "삼성전자우", "group_code": "ST", "is_preferred": 1},
        {**base, "symbol": "069500", "name": "KODEX 200", "group_code": "EF"},
    ])
    assert [row["symbol"] for row in store.instruments.search("삼성")] == ["005930", "005935"]
    assert store.instruments.search("100%") == []   # % 를 와일드카드로 보지 않는다
    assert store.instruments.symbols(["ST"]) == ["005930", "005935"]
    assert store.instruments.preferred_symbols() == {"005935"}
    summary = {row["group_code"]: row for row in store.instruments.group_summary()}
    assert summary["ST"]["total"] == 2 and summary["ST"]["preferred"] == 1


def test_collect_log_keys_and_latest(store: Store) -> None:
    log = store.collect_log
    log.record("minute", "005930", DAY, "ok", rows=381)
    log.record("minute", "000660", DAY, "empty")
    log.record("minute", "035420", DAY, "error", message="boom")
    assert log.keys("minute", ["ok", "empty"]) == {("005930", DAY), ("000660", DAY)}
    log.record("daily", "005930", DAY, "ok")
    assert log.latest_ok_date("daily", "005930") == DAY
    assert log.latest_ok_date("daily", "000660") is None
    assert [row["symbol"] for row in log.recent_errors("minute")] == ["035420"]


# ----- 2단계: 학습 테이블 -----

def test_train_runs_and_backtest_trades(store) -> None:
    import datetime as dt

    import pandas as pd

    from mps.common.timeutil import kst

    day = dt.date(2026, 3, 3)
    store.train_runs.record_run("r1", "compare", "A", "h1", {"x": 1}, day, day, 3, 1,
                                {"net_pnl": 10.0, "profit_factor": float("inf")}, model_path="models/r1.joblib")
    store.train_runs.record_run("r2", "compare", "B", "h1", {"x": 1}, day, day, 3, 2, {"net_pnl": -5.0})
    runs = store.train_runs.runs("compare")
    assert [run["run_id"] for run in runs] == ["r1", "r2"]
    assert runs[0]["metrics"]["profit_factor"] == "inf" and runs[0]["config"] == {"x": 1}
    assert store.train_runs.config_count() == 2
    with pytest.raises(ValueError):
        store.train_runs.record_run("r3", "other", "A", "h1", {}, day, day, 0, 0, {})
    trades = pd.DataFrame([{
        "fold": 0, "symbol": "AAA", "date": day, "entry_ts": pd.Timestamp(kst(day, dt.time(10, 1))),
        "exit_ts": pd.Timestamp(kst(day, dt.time(11, 0))), "entry_price": 10_010, "exit_price": 10_200,
        "qty": 10, "net_pnl": 1_500, "net_ret": 0.015, "exit_reason": "trail", "exp_ret": 0.002}])
    assert store.backtest_trades.upsert_frame("r1", trades) == 1
    back = store.backtest_trades.read_frame("r1")
    assert back.iloc[0]["entry_ts"] == kst(day, dt.time(10, 1)) and back.iloc[0]["date"] == day
    assert store.backtest_trades.count({"run_id": "r1"}) == 1
    assert store.backtest_trades.read_frame("r2").empty
