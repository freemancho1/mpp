"""raw 스키마·추가 전용 저장소·가상 데이터 생성기 테스트."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mps.collect import storage
from mps.collect.schema import SchemaError, validate_ticks
from mps.collect.synthetic import generate, generate_day, load_synthetic_config, run_generation
from mps.common.calendar import TradingCalendar
from mps.common.config import ConfigError, load_costs
from mps.common.ticks import price_limits, tick_size_array
from mps.common.timeutil import from_epoch_ns

COSTS = load_costs()
CAL = TradingCalendar.from_config()
DAY = dt.date(2026, 10, 19)


def _ticks(n: int = 3, start: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"ts": np.arange(start, start + n, dtype=np.int64), "symbol": "005930",
                         "price": 61200, "qty": 1, "side": 1})


# ----- 저장소 -----

def test_append_creates_new_parts_and_reads_back(tmp_path: Path) -> None:
    base = tmp_path / "raw" / "ticks"
    p1 = storage.append_part(validate_ticks(_ticks(3, 0)), base, "005930", DAY)
    p2 = storage.append_part(validate_ticks(_ticks(2, 3)), base, "005930", DAY)
    assert p1 != p2 and p1.name == "part-00000.parquet" and p2.name == "part-00001.parquet"
    df = storage.read_day(base, "005930", DAY)
    assert df["ts"].tolist() == [0, 1, 2, 3, 4]
    assert storage.list_days(base, "005930") == [DAY]


def test_existing_part_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "ticks"
    p1 = storage.append_part(validate_ticks(_ticks()), base, "005930", DAY)
    before = p1.read_bytes()
    # 다음 번호 계산이 기존 파일을 가리키게 만들어도 덮어쓰지 않아야 한다
    monkeypatch.setattr(storage, "_parts", lambda folder: [])
    with pytest.raises(storage.AppendOnlyError):
        storage.append_part(validate_ticks(_ticks(5)), base, "005930", DAY)
    assert p1.read_bytes() == before


def test_storage_has_no_delete_api() -> None:
    public = {n for n in dir(storage) if not n.startswith("_")}
    assert not any(w in n for n in public for w in ("delete", "remove", "unlink", "overwrite"))


def test_schema_rejects_bad_records() -> None:
    with pytest.raises(SchemaError):
        validate_ticks(_ticks().drop(columns=["side"]))
    bad = _ticks()
    bad.loc[1, "ts"] = -5
    with pytest.raises(SchemaError):
        validate_ticks(bad)
    bad = _ticks()
    bad.loc[0, "price"] = 0
    with pytest.raises(SchemaError):
        validate_ticks(bad)


# ----- 생성기 -----

@pytest.fixture(scope="module")
def days() -> list:
    cfg = load_synthetic_config(n_days=5)
    return list(generate(cfg, ["005930"], COSTS, CAL))


def test_prices_on_tick_grid_and_within_limits(days: list) -> None:
    prev = 61200
    for d in days:
        lower, upper = price_limits(prev, COSTS.price_limit_rate, COSTS.tick_size_table)
        prices = d.ticks["price"].to_numpy()
        assert (prices % tick_size_array(prices, COSTS.tick_size_table) == 0).all()
        assert prices.min() >= lower and prices.max() <= upper
        book_px = d.orderbook.filter(like="_px_").to_numpy().ravel()
        assert (book_px % tick_size_array(book_px, COSTS.tick_size_table) == 0).all()
        prev = d.close_price


def test_trades_respect_session_structure(days: list) -> None:
    for d in days:
        ts = [from_epoch_ns(int(x)) for x in d.ticks["ts"].to_numpy()[[0, 1, -2, -1]]]
        assert ts[0] == CAL.session_open(d.day)                 # 시가 단일가
        assert ts[-1] == CAL.session_close(d.day)               # 종가 단일가
        assert ts[-2] < CAL.closing_auction_start(d.day)        # 동시호가 구간 체결 없음
        assert d.ticks["side"].iloc[0] == 0 and d.ticks["side"].iloc[-1] == 0
        assert d.ticks["price"].iloc[-1] == d.close_price
        assert from_epoch_ns(int(d.orderbook["ts"].iloc[-1])) < CAL.closing_auction_start(d.day)


def test_days_are_consecutive_trading_days(days: list) -> None:
    ds = [d.day for d in days]
    assert all(CAL.is_trading_day(x) for x in ds)
    assert all(CAL.next_trading_day(a) == b for a, b in zip(ds, ds[1:]))


def test_seed_reproducible() -> None:
    cfg = load_synthetic_config(n_days=2)
    a = list(generate(cfg, ["005930"], COSTS, CAL))
    b = list(generate(cfg, ["005930"], COSTS, CAL))
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.ticks, y.ticks)
        pd.testing.assert_frame_equal(x.orderbook, y.orderbook)
    c = list(generate(load_synthetic_config(n_days=2, seed=7), ["005930"], COSTS, CAL))
    assert not a[0].ticks["price"].equals(c[0].ticks["price"])


def test_generate_day_rejects_holiday() -> None:
    cfg = load_synthetic_config()
    with pytest.raises(ValueError):
        generate_day(np.random.default_rng(0), "005930", dt.date(2026, 10, 9), 61200, cfg, COSTS, CAL)


def test_config_validation() -> None:
    with pytest.raises(ConfigError):
        load_synthetic_config(signal_strength=-0.1)
    with pytest.raises(ConfigError):
        load_synthetic_config(flow_coupling=1.5)


def test_run_generation_writes_only_under_synthetic(_isolate_data_root: Path) -> None:
    out = run_generation("t1", n_days=2)
    root = _isolate_data_root.resolve()
    assert Path(str(out["base"])) == root / "synthetic" / "t1"
    assert not (root / "raw").exists()
    assert (root / "synthetic" / "t1" / "raw" / "manifest.json").is_file()
    files = list((root / "synthetic" / "t1" / "raw").rglob("*.parquet"))
    assert len(files) == 4  # 2일 × (체결, 호가)
    with pytest.raises(FileExistsError):
        run_generation("t1", n_days=2)


@pytest.mark.parametrize("strength", [0.0, 0.08])
def test_daily_vol_matches_config_with_signal(strength: float) -> None:
    # 레짐 효과를 빼고(드리프트 0 추세일만) 장중 수익률 표준편차가 daily_vol 근처인지 본다
    regimes = {"trend": {"prob": 1.0, "daily_drift": 0.0}, "range": {"prob": 0.0, "reversion_per_min": 0.0},
               "volatile": {"prob": 0.0, "vol_mult": 1.0}}
    cfg = load_synthetic_config(n_days=60, signal_strength=strength, regimes=regimes)
    r = [np.log(d.close_price / d.ticks["price"].iloc[0]) for d in generate(cfg, ["005930"], COSTS, CAL)]
    assert 0.75 * cfg.daily_vol < float(np.std(r)) < 1.25 * cfg.daily_vol
