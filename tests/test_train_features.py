"""train/features.py: 미래 정보 누출 검사, 창 계산 값, 규칙 신호, 맥락 피처."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.train.features import compute_features, feature_columns
from mps.train.settings import load_strategy

N_SLOTS = 381
DAYS = [dt.date(2026, 3, 3), dt.date(2026, 3, 4)]


def make_bars(seed: int = 0, symbols: tuple[str, ...] = ("AAA", "069500")) -> pd.DataFrame:
    """종목·날마다 381칸 무작위 분봉 (load_bars 출력 모양)."""
    rng = np.random.default_rng(seed)
    frames = []
    for symbol in symbols:
        for day in DAYS:
            close = 10_000 * np.exp(np.cumsum(rng.normal(0, 0.002, N_SLOTS)))
            open_ = np.r_[close[0] * 0.999, close[:-1]]
            high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, N_SLOTS))
            low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, N_SLOTS))
            volume = rng.integers(0, 1_000, N_SLOTS)
            frames.append(pd.DataFrame({
                "symbol": symbol, "date": day, "slot": np.arange(N_SLOTS), "ts": pd.Timestamp(day, tz="Asia/Seoul"),
                "open": open_.round(), "high": high.round(), "low": low.round(), "close": close.round(),
                "volume": volume, "acml_value": np.cumsum(volume * close.round()), "filled": False,
                "prev_close": 10_000,
            }))
    bars = pd.concat(frames, ignore_index=True)
    for column in ("open", "high", "low", "close", "volume", "acml_value", "prev_close"):
        bars[column] = bars[column].astype(np.int64)
    return bars


def daily_for(bars: pd.DataFrame) -> pd.DataFrame:
    pairs = bars[["symbol", "date"]].drop_duplicates()
    return pairs.assign(atr_rate=0.03, ma_gap=0.01)


def test_no_future_leak() -> None:
    """t 칸 뒤의 분봉(같은 날 뒤 칸, 다음 날 전체)을 바꿔도 t 칸까지의 피처는 그대로다."""
    strategy = load_strategy()
    bars = make_bars()
    base = compute_features(bars, daily_for(bars), strategy)
    columns = feature_columns(strategy, with_signals=True)
    rng = np.random.default_rng(1)
    for t in (0, 14, 15, 100, 379, 380):
        changed = bars.copy()
        later = (changed["date"] == DAYS[1]) | (changed["slot"] > t)
        for column in ("open", "high", "low", "close", "volume", "acml_value"):
            changed.loc[later, column] = rng.integers(1_000, 99_999, int(later.sum()))
        after = compute_features(changed, daily_for(changed), strategy)
        kept = (base["date"] == DAYS[0]) & (base["slot"] <= t)
        pd.testing.assert_frame_equal(base.loc[kept, columns].reset_index(drop=True),
                                      after.loc[kept, columns].reset_index(drop=True))


def test_window_values() -> None:
    strategy = load_strategy()
    bars = make_bars()
    features = compute_features(bars, daily_for(bars), strategy)
    day = features[(features["symbol"] == "AAA") & (features["date"] == DAYS[0])].reset_index(drop=True)
    raw = bars[(bars["symbol"] == "AAA") & (bars["date"] == DAYS[0])].reset_index(drop=True)
    assert day.loc[30, "ret_5"] == pytest.approx(raw.loc[30, "close"] / raw.loc[25, "close"] - 1)
    assert np.isnan(day.loc[4, "ret_5"])                         # 같은 날 5칸 전이 없다
    returns = raw["close"] / raw["close"].shift() - 1
    assert day.loc[40, "vol"] == pytest.approx(returns.iloc[26:41].std(ddof=0))
    vwap = raw.loc[50, "acml_value"] / raw["volume"].iloc[:51].sum()
    assert day.loc[50, "vwap_dist"] == pytest.approx(raw.loc[50, "close"] / vwap - 1)
    # 시가 범위(09:00~09:14)는 14칸이 끝나야 정해진다
    assert np.isnan(day.loc[13, "or_pos"]) and not np.isnan(day.loc[14, "or_pos"])
    or_high = raw["high"].iloc[:15].max()
    assert day.loc[100, "or_break_atr"] == pytest.approx((raw.loc[100, "close"] - or_high) / (0.03 * 10_000))
    assert day.loc[0, "gap_open"] == pytest.approx(raw.loc[0, "open"] / 10_000 - 1)


def test_orb_signal_fires_once_on_cross() -> None:
    strategy = load_strategy()
    bars = make_bars()
    mask = (bars["symbol"] == "AAA") & (bars["date"] == DAYS[0])
    # 시가 범위 10,000 고정 → 칸 30 에서 돌파해 계속 위에 머문다
    flat = np.full(N_SLOTS, 10_000)
    flat[30:] = 10_100
    for column in ("open", "high", "low", "close"):
        bars.loc[mask, column] = flat
    features = compute_features(bars, daily_for(bars), strategy)
    day = features[(features["symbol"] == "AAA") & (features["date"] == DAYS[0])]
    assert list(day.loc[day["sig_orb"] == 1, "slot"]) == [30]


def test_context_features_match_context_symbol() -> None:
    strategy = load_strategy()
    bars = make_bars()
    features = compute_features(bars, daily_for(bars), strategy)
    aaa = features[features["symbol"] == "AAA"].reset_index(drop=True)
    ctx = features[features["symbol"] == "069500"].reset_index(drop=True)
    np.testing.assert_array_equal(aaa["ctx_ret_5"].to_numpy(), ctx["ret_5"].to_numpy())
    assert len(features) == len(bars)


def test_rejects_ragged_days() -> None:
    bars = make_bars().iloc[:-1]
    with pytest.raises(ValueError):
        compute_features(bars, daily_for(bars), load_strategy())
