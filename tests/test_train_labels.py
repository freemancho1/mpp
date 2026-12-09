"""common/exits.py 와 train/labels.py: 청산 규칙별 경로, 비용, 가격제한, 행렬 계산 = 한 봉씩 계산."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.common.config import load_market
from mps.common.costs import load_costs, net_return_rate, price_limits, round_to_tick, shift_ticks
from mps.common.exits import REASON_BREAKEVEN, REASON_FORCE, REASON_STOP, REASON_TRAIL, ExitPlan
from mps.train.data import session_slots
from mps.train.labels import decision_window, force_close_slot, label_day, label_decisions
from mps.train.settings import load_strategy

SLOTS = session_slots(load_market())
FINAL = force_close_slot(SLOTS, dt.time(15, 15))
N = len(SLOTS)


@pytest.fixture
def setup():
    return load_strategy(), load_costs()


def reference(open_, high, low, close, decision, atr, prev_close, strategy, costs):
    """ExitPlan 으로 한 봉씩 따라간 결과 (진입가, 청산 칸, 청산가, 사유). 살 수 없으면 None."""
    table = costs.tick_size_table
    lower, upper = price_limits(prev_close, costs.price_limit_rate, table)
    quote = round_to_tick(open_[decision + 1], table, "up")
    if quote >= upper:
        return None
    entry = shift_ticks(quote, costs.slippage_ticks, table)
    plan = ExitPlan(entry, atr, strategy.exits, costs)
    for j in range(decision + 1, FINAL + 1):
        fill = plan.on_bar(open_[j], high[j], low[j], close[j], lower, j == FINAL)
        if fill is not None:
            return entry, j, fill.price, fill.reason
    raise AssertionError("강제 청산 칸까지 가면 반드시 청산된다")


def flat_day(price: float = 10_000.0) -> tuple[np.ndarray, ...]:
    values = np.full(N, price)
    return values.copy(), values.copy(), values.copy(), values.copy(), np.full(N, 100.0)


def run_one(day, decision, atr, prev_close, strategy, costs):
    open_, high, low, close, volume = day
    out = label_day(open_, high, low, close, volume, np.array([decision]), atr, prev_close, FINAL,
                    strategy.exits, costs, strategy.entry.min_win_return)
    return out.iloc[0] if len(out) else None


def test_windows() -> None:
    strategy = load_strategy()
    first, last = decision_window(SLOTS, strategy)
    assert SLOTS[first] == dt.time(9, 15) and SLOTS[last + 1] == dt.time(14, 30)
    assert SLOTS[FINAL] == dt.time(15, 14)


def test_hard_stop_and_gap_down(setup) -> None:
    strategy, costs = setup
    day = flat_day()
    open_, high, low, close, _ = day
    # 칸 100 에서 진입(10,010 = 10,000 + 1틱), 칸 120 에서 저가가 초기 손절가(10,010 − 0.5×300 = 9,860) 아래
    low[120] = 9_800
    row = run_one(day, 99, 300.0, 10_000, strategy, costs)
    assert (row["entry_price"], row["exit_slot"], row["exit_reason"]) == (10_010, 120, REASON_STOP)
    assert row["exit_price"] == 9_850       # 9,860 → 호가 내림 9,860 → 1틱 아래 9,850
    assert row["net_ret"] == pytest.approx(net_return_rate(10_010, 9_850, costs))
    assert row["label"] == 0
    # 손절가 아래로 갭 하락해 시작하면 시가에 판다
    open_[120], high[120], low[120] = 9_500, 9_600, 9_400
    row = run_one(day, 99, 300.0, 10_000, strategy, costs)
    assert row["exit_price"] == 9_490


def test_breakeven_and_force_close(setup) -> None:
    strategy, costs = setup
    day = flat_day()
    open_, high, low, close, _ = day
    # 고점이 진입가 + 0.3×ATR(90) 을 넘으면 손절가가 비용 본전으로 오른다 → 다시 내려오면 본전 청산
    high[110] = 10_120
    # 본전 손절가(약 10,050)보다 위에서 머물다가 칸 130 에서 내려온다
    open_[111:] = high[111:] = low[111:] = close[111:] = 10_100
    low[130] = 10_000
    row = run_one(day, 99, 300.0, 10_000, strategy, costs)
    assert row["exit_reason"] == REASON_BREAKEVEN and row["exit_slot"] == 130
    assert row["net_ret"] >= 0 and row["label"] == 0       # 본전은 승리가 아니다
    # 아무 조건에도 안 걸리면 15:14 칸 종가에 판다
    row = run_one(flat_day(), 99, 300.0, 10_000, strategy, costs)
    assert row["exit_reason"] == REASON_FORCE and row["exit_slot"] == FINAL
    assert row["exit_price"] == 9_990


def test_trailing_stop_after_rally(setup) -> None:
    strategy, costs = setup
    day = flat_day()
    open_, high, low, close, _ = day
    # 10,700 까지 오른 뒤(ATR 300 의 1배 넘음 → 조임 0.3×300 = 90) 고점 대비 90 이상 밀리면 추적 손절
    for j in range(101, 150):
        open_[j] = close[j] = high[j] = low[j] = 10_000 + (j - 100) * 15
    for j in range(150, N):
        open_[j] = close[j] = high[j] = low[j] = 10_700
    low[160] = 10_600
    row = run_one(day, 99, 300.0, 10_000, strategy, costs)
    assert row["exit_reason"] == REASON_TRAIL and row["exit_slot"] == 160
    # 고점 10,735 − 90 = 10,645 → 호가 내림 10,640 → 1틱 아래 10,630
    assert row["exit_price"] == 10_630
    assert row["label"] == 1


def test_price_limits(setup) -> None:
    strategy, costs = setup
    lower, upper = price_limits(10_000, costs.price_limit_rate, costs.tick_size_table)
    # 상한가에서 시작하는 칸은 살 수 없다
    day = flat_day(float(upper))
    assert run_one(day, 99, 300.0, 10_000, strategy, costs) is None
    # 하한가에서는 팔 수 없어 넘어간다 → 하한가가 풀린 칸에서 판다
    day = flat_day()
    open_, high, low, close, _ = day
    open_[120:125] = high[120:125] = low[120:125] = close[120:125] = lower
    open_[125] = low[125] = 9_000            # 하한가가 풀렸지만 아직 손절가 아래
    row = run_one(day, 99, 300.0, 10_000, strategy, costs)
    assert row["exit_slot"] == 125


def test_vector_matches_bar_by_bar(setup) -> None:
    """무작위 경로 200개에서 행렬 계산 = ExitPlan 한 봉씩 계산 (진입가·청산 칸·청산가·사유)."""
    strategy, costs = setup
    rng = np.random.default_rng(7)
    first, last = decision_window(SLOTS, strategy)
    for case in range(200):
        base = rng.choice([1_800, 9_000, 49_000, 120_000])
        vol = rng.choice([0.001, 0.003, 0.01])
        close = base * np.exp(np.cumsum(rng.normal(0, vol, N)))
        open_ = np.r_[base, close[:-1]] * np.exp(rng.normal(0, vol / 3, N))
        high = np.maximum(open_, close) * (1 + rng.uniform(0, vol, N))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, vol, N))
        atr = base * rng.choice([0.01, 0.03, 0.08])
        decisions = np.sort(rng.choice(np.arange(first, last + 1), 12, replace=False))
        out = label_day(open_, high, low, close, np.full(N, 1.0), decisions, atr, int(base), FINAL,
                        strategy.exits, costs, strategy.entry.min_win_return).set_index("slot")
        for decision in decisions:
            expected = reference(open_, high, low, close, decision, atr, int(base), strategy, costs)
            if expected is None:
                assert decision not in out.index
                continue
            row = out.loc[decision]
            got = (row["entry_price"], row["exit_slot"], row["exit_price"], row["exit_reason"])
            assert got == expected, (case, decision)


def test_label_decisions_skips_missing_atr(setup) -> None:
    strategy, costs = setup
    open_, high, low, close, volume = flat_day()
    bars = pd.DataFrame({"symbol": np.repeat(["AAA", "BBB"], N), "date": dt.date(2026, 3, 3),
                         "slot": np.tile(np.arange(N), 2), "open": np.tile(open_, 2), "high": np.tile(high, 2),
                         "low": np.tile(low, 2), "close": np.tile(close, 2), "volume": np.tile(volume, 2),
                         "prev_close": 10_000})
    daily = pd.DataFrame({"symbol": ["AAA", "BBB"], "date": dt.date(2026, 3, 3), "atr_rate": [0.03, np.nan]})
    decisions = pd.DataFrame({"symbol": ["AAA", "BBB"], "date": dt.date(2026, 3, 3), "slot": [99, 99]})
    out = label_decisions(bars, daily, decisions, SLOTS, strategy, costs)
    assert list(out["symbol"]) == ["AAA"]
    assert out.iloc[0]["exit_reason"] == REASON_FORCE


def test_exit_plan_rejects_bad_atr(setup) -> None:
    strategy, costs = setup
    with pytest.raises(ValueError):
        ExitPlan(10_000, 0.0, strategy.exits, costs)
    # 조임 배수가 더 크면 설정 검증에서 막힌다 (손절가가 내려갈 수 있다)
    assert dataclasses.replace(strategy.exits, tighten_trail_atr=0.3).tighten_trail_atr <= strategy.exits.trail_atr
