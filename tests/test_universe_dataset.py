"""학습 종목군 분봉 표본 데이터셋 테스트 (가짜 분봉으로 끝까지, 미래 정보 누출 검사 포함)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.common.calendar import TradingCalendar
from mps.common.config import load_costs, load_risk_limits, load_strategy
from mps.common.timeutil import kst, to_epoch_ns
from mps.features.minute_bars import bars_from_minutes
from mps.features.universe_dataset import (
    MARKET_COLUMNS,
    build_universe_dataset,
    market_context,
    membership,
    minute_feature_columns,
)

CAL = TradingCalendar.from_config()
ST, COSTS, LIMITS = load_strategy(), load_costs(), load_risk_limits()
DAYS = [d.date() for d in pd.bdate_range("2026-03-02", periods=30) if CAL.is_trading_day(d.date())]
SYMS = ["A00001", "B00002", "C00003"]
INDEX = "069500"


def _day_minutes(symbol: str, day: dt.date, rng: np.random.Generator, start_px: int) -> pd.DataFrame:
    n = 381  # 09:00~15:19 (380) + 15:30
    steps = rng.choice([-10, 0, 10], size=n)
    px = np.maximum(start_px + np.cumsum(steps), 1000)
    times = [dt.time(9 + (9 * 60 + i) // 60 - 9, (9 * 60 + i) % 60) for i in range(380)] + [dt.time(15, 30)]
    vol = rng.integers(8000, 20000, size=n)
    return pd.DataFrame({"ts": [to_epoch_ns(kst(day, t)) for t in times], "symbol": symbol,
                         "open": px, "high": px + 10, "low": px - 10, "close": px, "volume": vol,
                         "acml_value": np.cumsum(px * vol)})


def _bars() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    bars, daily = [], []
    last = {s: 10000 + 2000 * k for k, s in enumerate([*SYMS, INDEX])}
    for day in DAYS:
        m = pd.concat([_day_minutes(s, day, rng, last[s]) for s in [*SYMS, INDEX]], ignore_index=True)
        b, d, _ = bars_from_minutes(m, day, CAL)
        bars.append(b)
        daily.append(d)
        last = {r.symbol: int(r.close) for r in d.itertuples()}
    b = pd.concat(bars, ignore_index=True).sort_values(["symbol", "day", "bar_idx"], kind="stable")
    d = pd.concat(daily, ignore_index=True).sort_values(["symbol", "day"], kind="stable")
    return b.reset_index(drop=True), d.reset_index(drop=True)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bars, daily = _bars()
    # 3월: A, B / 4월부터: B, C (C 는 4월부터만 표본)
    monthly = pd.DataFrame({"month": ["2026-03-02", "2026-03-02", "2026-04-01", "2026-04-01"],
                            "symbol": ["A00001", "B00002", "B00002", "C00003"], "rank": [1, 2, 1, 2]})
    return bars, daily, monthly


def _build(bars: pd.DataFrame, daily: pd.DataFrame, monthly: pd.DataFrame,
           adj: pd.DataFrame | None = None) -> tuple[pd.DataFrame, object]:
    adj = adj if adj is not None else daily.rename(columns={"close": "adj_close"})[["symbol", "day", "adj_close"]]
    return build_universe_dataset(bars, daily, adj, monthly, ST, COSTS, LIMITS, CAL, every=5,
                                  index_symbol=INDEX, basis_tolerance=0.005)


def test_membership_is_point_in_time(data) -> None:
    _, _, monthly = data
    m = membership(monthly, [dt.date(2026, 3, 31), dt.date(2026, 4, 1), dt.date(2026, 2, 27)])
    assert set(m[m["day"] == "2026-03-31"]["symbol"]) == {"A00001", "B00002"}
    assert set(m[m["day"] == "2026-04-01"]["symbol"]) == {"B00002", "C00003"}
    assert m[m["day"] == "2026-02-27"].empty  # 첫 달 이전은 없음


def test_dataset_end_to_end(data) -> None:
    bars, daily, monthly = data
    ds, rep = _build(bars, daily, monthly)
    assert len(ds) > 0 and rep.labeled == len(ds)
    assert set(minute_feature_columns(ST)) <= set(ds.columns)
    assert not any(c.startswith(("flow_", "book_", "spread_")) for c in minute_feature_columns(ST))
    assert ds["end_ts"].is_monotonic_increasing
    # 종목군에 든 날만
    c_days = pd.to_datetime(ds[ds["symbol"] == "C00003"]["day"])
    a_days = pd.to_datetime(ds[ds["symbol"] == "A00001"]["day"])
    assert (c_days >= "2026-04-01").all() and (a_days < "2026-04-01").all()
    assert not (ds["symbol"] == INDEX).any()
    # 표본 시각: 진입 시간 안, 5분 간격
    assert ((ds["bar_idx"] + 1) % 5 == 0).all()
    # 일봉 창(20일)이 차기 전에는 daily_atr 이 없어 라벨이 없다
    assert pd.to_datetime(ds["day"]).min() > pd.Timestamp(DAYS[13])
    assert ds["label"].isin([0, 1]).all() and ds["entry_row"].gt(ds["row"]).all()


def test_market_context_uses_only_same_bar(data) -> None:
    bars, _, monthly = data
    members = membership(monthly, DAYS)
    ctx = market_context(bars, members, INDEX)
    day, k = pd.Timestamp(DAYS[5]), 100
    later = bars.copy()
    hit = (pd.to_datetime(later["day"]) == day) & (later["bar_idx"] > k)
    later.loc[hit, ["open", "high", "low", "close"]] *= 3
    ctx2 = market_context(later, members, INDEX)
    a = ctx[(ctx["day"] == day) & (ctx["bar_idx"] <= k)].reset_index(drop=True)
    b = ctx2[(ctx2["day"] == day) & (ctx2["bar_idx"] <= k)].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert ctx[MARKET_COLUMNS].notna().all().all()


def test_features_do_not_depend_on_future_bars(data) -> None:
    bars, daily, monthly = data
    ds, _ = _build(bars, daily, monthly)
    cut = ds.iloc[len(ds) // 2]
    later = bars.copy()
    after = later["end_ts"] > cut["end_ts"]
    later.loc[after, ["open", "high", "low", "close"]] += 500
    later.loc[after, "volume"] *= 2
    later_daily = daily.copy()
    later_daily.loc[pd.to_datetime(later_daily["day"]) >= pd.Timestamp(cut["day"]), ["high", "close"]] += 500
    ds2, _ = _build(later, later_daily, monthly)
    cols = minute_feature_columns(ST)
    key = ["symbol", "end_ts"]
    a = ds[ds["end_ts"] <= cut["end_ts"]].set_index(key)[cols]
    b = ds2[ds2["end_ts"] <= cut["end_ts"]].set_index(key)[cols]
    common = a.index.intersection(b.index)
    assert len(common) > 0
    pd.testing.assert_frame_equal(a.loc[common], b.loc[common])


def test_split_masks_prev_day_features(data) -> None:
    bars, daily, monthly = data
    adj = daily.rename(columns={"close": "adj_close"})[["symbol", "day", "adj_close"]].copy()
    split_day = pd.Timestamp(DAYS[20])
    before = (adj["symbol"] == "B00002") & (pd.to_datetime(adj["day"]) < split_day)
    adj.loc[before, "adj_close"] = adj.loc[before, "adj_close"] / 2  # 수정주가: 분할 전 가격이 절반으로 보임
    ds, rep = _build(bars, daily, monthly, adj)
    assert [b[:2] for b in rep.basis_breaks] == [("B00002", str(split_day.date()))]
    b_after = ds[(ds["symbol"] == "B00002") & (pd.to_datetime(ds["day"]) >= split_day)]
    assert b_after.empty  # 창 동안 daily_atr 이 없어 라벨이 만들어지지 않는다
    assert len(ds[ds["symbol"] == "C00003"]) > 0


def test_liquidity_filter_uses_decision_bar_not_entry_bar(data) -> None:
    """체결 가능성 필터가 결정 시점에 모르는 진입 분봉 거래량에 의존하지 않는지 (표본 선택 누출 검사)."""
    bars, daily, monthly = data
    base, _ = _build(bars, daily, monthly)
    # 표본 시점(bar_idx+1 이 5의 배수)의 바로 다음 분봉 = 진입 분봉 거래량만 0 으로 바꾼다
    thin = bars.copy()
    entry_bar = (thin["bar_idx"] % 5 == 0) & (thin["bar_idx"] > 0)
    thin.loc[entry_bar, "volume"] = 0
    changed, _ = _build(thin, daily, monthly)
    key = ["symbol", "end_ts"]
    assert set(map(tuple, base[key].to_numpy())) == set(map(tuple, changed[key].to_numpy()))
