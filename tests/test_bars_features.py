"""분봉 집계·피처 테스트 (미래 정보 누출 검사 포함)."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.collect.synthetic import generate, load_synthetic_config
from mps.common.calendar import TradingCalendar
from mps.common.config import load_costs, load_strategy
from mps.common.timeutil import kst, to_epoch_ns
from mps.features.bars import BAR_COLUMNS, build_bars, daily_summary
from mps.features.features import KEY_COLUMNS, compute_features, daily_stats_before, feature_columns

CAL = TradingCalendar.from_config()
COSTS = load_costs()
ST = load_strategy()
FP = ST.features
N_BARS = 380


@pytest.fixture(scope="module")
def raw_days() -> list:
    return list(generate(load_synthetic_config(n_days=4), ["005930"], COSTS, CAL))


@pytest.fixture(scope="module")
def bars_daily(raw_days: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    bars = pd.concat([build_bars(d.ticks, d.orderbook, d.symbol, d.day, CAL) for d in raw_days], ignore_index=True)
    daily = pd.DataFrame([daily_summary(d.ticks, d.symbol, d.day) for d in raw_days])
    return bars, daily


# ----- 분봉 -----

def _manual_ticks(day: dt.date) -> tuple[pd.DataFrame, pd.DataFrame]:
    o = to_epoch_ns(kst(day, dt.time(9, 0)))
    s = 1_000_000_000
    ticks = pd.DataFrame({
        "ts": [o, o + 10 * s, o + 59 * s, o + 60 * s, o + 185 * s, to_epoch_ns(kst(day, dt.time(15, 30)))],
        "symbol": "005930",
        "price": [61200, 61300, 61100, 61400, 61500, 62000],
        "qty": [100, 5, 7, 3, 2, 50],
        "side": [0, 1, -1, 1, 1, 0],
    })
    cols = {"ts": [o + 30 * s, o + 60 * s], "symbol": ["005930"] * 2}
    for i in range(1, 11):
        cols[f"ask_px_{i}"] = [61200 + 100 * i] * 2
        cols[f"ask_qty_{i}"] = [10, 30]
        cols[f"bid_px_{i}"] = [61200 - 100 * (i - 1)] * 2
        cols[f"bid_qty_{i}"] = [20, 10]
    return ticks, pd.DataFrame(cols)


def test_bar_aggregation_by_hand() -> None:
    day = dt.date(2026, 10, 19)
    ticks, book = _manual_ticks(day)
    bars = build_bars(ticks, book, "005930", day, CAL)
    assert list(bars.columns) == BAR_COLUMNS
    assert len(bars) == N_BARS
    b0, b1, b2, b3 = (bars.iloc[i] for i in range(4))
    assert (b0.open, b0.high, b0.low, b0.close, b0.volume) == (61200, 61300, 61100, 61100, 112)
    assert (b0.buy_vol, b0.sell_vol, b0.n_trades) == (5, 7, 3)
    assert (b1.open, b1.close, b1.volume) == (61400, 61400, 3)       # 09:01:00 체결은 둘째 분봉
    assert (b2.open, b2.high, b2.low, b2.close, b2.volume) == (61400, 61400, 61400, 61400, 0)  # 빈 분봉
    assert (b3.close, b3.volume) == (61500, 2)
    # 호가: 09:00:30 스냅샷만 첫 분봉 끝(09:01) 이전. 09:01:00 스냅샷은 둘째 분봉부터
    assert (b0.bid_qty, b0.ask_qty) == (200, 100)
    assert (b1.bid_qty, b1.ask_qty) == (100, 300)
    # 15:30 종가 단일가는 분봉에 없다
    assert bars["close"].iloc[-1] == 61500
    assert daily_summary(ticks, "005930", day)["close"] == 62000


def test_bars_do_not_use_future_ticks(raw_days: list) -> None:
    d = raw_days[1]
    full = build_bars(d.ticks, d.orderbook, d.symbol, d.day, CAL)
    for k in (0, 37, 200, N_BARS - 2):
        cut = int(full["end_ts"].iloc[k])
        t2 = d.ticks.copy()
        fut = t2["ts"] >= cut
        t2.loc[fut, "price"] = 99000
        t2.loc[fut, "qty"] = 1
        b2 = d.orderbook.copy()
        b2.loc[b2["ts"] >= cut, "bid_qty_1"] = 10**9
        part = build_bars(t2, b2, d.symbol, d.day, CAL)
        pd.testing.assert_frame_equal(full.iloc[: k + 1], part.iloc[: k + 1])


# ----- 피처 -----

def test_feature_columns_and_shape(bars_daily: tuple) -> None:
    bars, daily = bars_daily
    f = compute_features(bars, daily, FP, N_BARS)
    assert list(f.columns) == KEY_COLUMNS + feature_columns(FP)
    assert len(f) == len(bars)
    assert np.isfinite(f[feature_columns(FP)].to_numpy(dtype=float)[~np.isnan(f[feature_columns(FP)].to_numpy(dtype=float))]).all()


def test_opening_range_only_after_window(bars_daily: tuple) -> None:
    bars, daily = bars_daily
    f = compute_features(bars, daily, FP, N_BARS)
    n = FP.opening_range_minutes
    first = f[f["day"] == f["day"].iloc[0]]
    assert first["or_high"].iloc[: n - 1].isna().all()
    assert first["or_high"].iloc[n - 1:].notna().all()
    assert first["or_high"].iloc[-1] == bars["high"].iloc[:n].max()


def test_first_day_has_no_previous_daily_features(bars_daily: tuple) -> None:
    bars, daily = bars_daily
    f = compute_features(bars, daily, FP, N_BARS)
    day0 = f["day"] == f["day"].iloc[0]
    assert f.loc[day0, ["gap", "prev_range"]].isna().all().all()
    day1 = f["day"] == sorted(f["day"].unique())[1]
    assert f.loc[day1, "gap"].notna().all()


def _perturb_after(bars: pd.DataFrame, daily: pd.DataFrame, cut_row: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """cut_row 이후 분봉과, 그 분봉이 속한 날 이후의 일봉을 무작위로 바꾼다 (모두 cut 시점에는 미래 정보)."""
    rng = np.random.default_rng(1)
    b = bars.copy()
    fut = b.index > cut_row
    for col in ("open", "high", "low", "close"):
        b.loc[fut, col] = rng.integers(40000, 80000, fut.sum()) // 100 * 100
    for col in ("volume", "value", "buy_vol", "sell_vol", "bid_qty", "ask_qty"):
        b.loc[fut, col] = rng.integers(1, 10**6, fut.sum())
    d = daily.copy()
    cut_day = bars.loc[cut_row, "day"]
    later = pd.to_datetime(d["day"]) >= cut_day
    for col in ("open", "high", "low", "close", "volume"):
        d.loc[later, col] = rng.integers(40000, 80000, later.sum())
    return b, d


@pytest.mark.parametrize("cut_row", [0, 10, 14, 15, 379, 380, 600, 1139])
def test_features_have_no_future_leak(bars_daily: tuple, cut_row: int) -> None:
    bars, daily = bars_daily
    full = compute_features(bars, daily, FP, N_BARS)

    # (1) 미래 데이터를 바꿔도 cut 까지 피처가 같아야 한다
    b2, d2 = _perturb_after(bars, daily, cut_row)
    pert = compute_features(b2, d2, FP, N_BARS)
    pd.testing.assert_frame_equal(full.iloc[: cut_row + 1], pert.iloc[: cut_row + 1])

    # (2) 미래 데이터를 잘라내도 같아야 한다 (실시간 엔진 상황: 당일 일봉 없음)
    cut_day = bars.loc[cut_row, "day"]
    trunc = compute_features(bars.iloc[: cut_row + 1], daily[pd.to_datetime(daily["day"]) < cut_day], FP, N_BARS)
    pd.testing.assert_frame_equal(full.iloc[: cut_row + 1], trunc)


# ----- 청산 계산용 일봉 값 (전일까지) -----

FP2 = dataclasses.replace(FP, daily_atr_window=2, daily_ma_window=2)


def test_daily_stats_use_only_previous_days(bars_daily: tuple) -> None:
    bars, daily = bars_daily
    f = compute_features(bars, daily, FP2, N_BARS)
    d = daily.sort_values("day").reset_index(drop=True)
    days = sorted(f["day"].unique())
    # 셋째 날 값 = 첫째·둘째 날 일봉으로만 계산
    tr1 = max(d.high[1] - d.low[1], abs(d.high[1] - d.close[0]), abs(d.low[1] - d.close[0]))
    row = f[f["day"] == days[2]].iloc[0]
    assert row["prev_close"] == d.close[1]
    assert row["daily_ma"] == pytest.approx((d.close[0] + d.close[1]) / 2)
    assert row["daily_atr"] == pytest.approx((d.high[0] - d.low[0] + tr1) / 2)  # 첫날 TR 은 고가−저가
    assert f[f["day"] == days[1]]["daily_atr"].isna().all()  # 둘째 날: 일봉 1개뿐 → 창(2) 미달
    row4 = f[f["day"] == days[3]].iloc[0]
    tr2 = max(d.high[2] - d.low[2], abs(d.high[2] - d.close[1]), abs(d.low[2] - d.close[1]))
    assert row4["daily_atr"] == pytest.approx((tr1 + tr2) / 2)
    # 엔진의 장 시작 전 갱신 함수와 같은 값
    pre = daily_stats_before(daily, FP2, "005930", pd.Timestamp(days[3]))
    assert pre["daily_atr"] == pytest.approx(row4["daily_atr"]) and pre["prev_close"] == row4["prev_close"]


@pytest.mark.parametrize("cut_row", [379, 380, 760, 1139])
def test_daily_stats_have_no_future_leak(bars_daily: tuple, cut_row: int) -> None:
    bars, daily = bars_daily
    full = compute_features(bars, daily, FP2, N_BARS)
    b2, d2 = _perturb_after(bars, daily, cut_row)
    pert = compute_features(b2, d2, FP2, N_BARS)
    cols = ["daily_atr", "daily_ma", "prev_close"]
    pd.testing.assert_frame_equal(full[cols].iloc[: cut_row + 1], pert[cols].iloc[: cut_row + 1])
