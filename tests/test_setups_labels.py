"""셋업 탐지·Triple Barrier 라벨 테스트."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.collect.synthetic import generate, load_synthetic_config
from mps.common.calendar import TradingCalendar
from mps.common.config import LabelParams, load_costs, load_strategy
from mps.common.costs import slipped_price
from mps.common.timeutil import kst, to_epoch_ns
from mps.features.bars import build_bars, daily_summary
from mps.features.features import compute_features
from mps.features.labels import barrier_prices, force_close_bar_idx, label_events, net_return
from mps.models.setups import detect_setups

CAL = TradingCalendar.from_config()
COSTS = load_costs()
ST = load_strategy()
DAY = dt.date(2026, 10, 19)
LP = LabelParams(upper_atr=4.0, lower_atr=2.0, min_upper_cost_mult=0.0, max_holding_minutes=5)


def _frame(opens, highs, lows, closes, atr=100.0, start_idx=100) -> pd.DataFrame:
    n = len(opens)
    o = to_epoch_ns(kst(DAY, dt.time(9, 0)))
    idx = np.arange(start_idx, start_idx + n)
    return pd.DataFrame({
        "symbol": "005930", "day": pd.Timestamp(DAY), "bar_idx": idx,
        "end_ts": o + (idx + 1) * 60_000_000_000,
        "open": opens, "high": highs, "low": lows, "close": closes, "atr": atr,
    })


def _event(row: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"row": [row], "setup": ["test"]})


def test_force_close_bar_idx() -> None:
    assert force_close_bar_idx(CAL) == 374  # 15:14~15:15 분봉


def test_barrier_prices_on_tick_grid() -> None:
    upper, lower = barrier_prices(61300, 100.0, LP, COSTS)
    assert (upper, lower) == (61700, 61100)
    upper2, _ = barrier_prices(61300, 33.3, LP, COSTS)
    assert upper2 == 61500 and upper2 % 100 == 0   # 61433.2 → 올림


def test_upper_barrier_hit() -> None:
    # 진입: 분봉1 시가 61200 + 1틱 = 61300, 배리어 61700 / 61100
    f = _frame([61200, 61200, 61400, 61600], [61200, 61300, 61500, 61800], [61200, 61200, 61300, 61500],
               [61200, 61300, 61500, 61700])
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.entry_price == 61300 and lab.upper == 61700 and lab.lower == 61100
    assert lab.exit_reason == "target" and lab.exit_row == 3
    assert lab.exit_price == 61600          # 61700 − 1틱 슬리피지
    assert lab.net_ret == pytest.approx(net_return(61300, 61600, COSTS))
    assert lab.label == 1 and lab.t_end == f.end_ts.iloc[3]


def test_lower_barrier_hit() -> None:
    f = _frame([61200, 61200, 61200], [61200, 61300, 61200], [61200, 61200, 61000], [61200, 61200, 61100])
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.exit_reason == "stop" and lab.exit_price == 61000 and lab.label == 0


def test_both_barriers_same_bar_is_stop() -> None:
    f = _frame([61200, 61200, 61200], [61200, 61300, 61800], [61200, 61200, 61000], [61200, 61200, 61400])
    assert label_events(f, _event(), LP, COSTS, CAL).iloc[0].exit_reason == "stop"


def test_gap_through_stop_exits_at_open() -> None:
    f = _frame([61200, 61200, 60800], [61200, 61300, 60900], [61200, 61200, 60700], [61200, 61200, 60800])
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.exit_reason == "stop_gap" and lab.exit_price == 60700  # 60800 − 1틱


def test_time_limit_exit_at_close() -> None:
    n = 8
    f = _frame([61200] * n, [61300] * n, [61200] * n, [61200] * n)
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.exit_reason == "time" and lab.exit_row == 1 + LP.max_holding_minutes - 1
    assert lab.holding_minutes == LP.max_holding_minutes


def test_gross_gain_is_loss_after_costs() -> None:
    # 시간 만료 시 61400 청산: 총이익 +100원/주 이지만 비용 후 손실
    n = 8
    f = _frame([61200] * n, [61400] * n, [61200] * n, [61200] + [61500] * (n - 1))
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.exit_price == 61400 and lab.exit_price > lab.entry_price
    assert lab.net_ret < 0 and lab.label == 0


def test_force_close_truncates_holding() -> None:
    f = _frame([61200] * 4, [61300] * 4, [61200] * 4, [61200] * 4, start_idx=372)
    lab = label_events(f, _event(), LP, COSTS, CAL).iloc[0]
    assert lab.exit_reason == "force_close" and f.bar_idx.iloc[lab.exit_row] == 374


def test_events_without_entry_bar_are_dropped() -> None:
    f = _frame([61200] * 3, [61300] * 3, [61200] * 3, [61200] * 3, start_idx=374)
    assert label_events(f, _event(0), LP, COSTS, CAL).empty      # 다음 분봉이 강제 청산 이후
    f2 = _frame([61200] * 2, [61300] * 2, [61200] * 2, [61200] * 2)
    assert label_events(f2, _event(1), LP, COSTS, CAL).empty     # 다음 분봉 없음


def test_entry_never_crosses_day() -> None:
    a = _frame([61200] * 2, [61300] * 2, [61200] * 2, [61200] * 2, start_idx=378)
    b = a.copy()
    b["day"] = pd.Timestamp(DAY + dt.timedelta(days=1))
    b["bar_idx"] = [0, 1]
    f = pd.concat([a, b], ignore_index=True)
    assert label_events(f, _event(1), LP, COSTS, CAL).empty


# ----- 실제 파이프라인 위에서 -----

@pytest.fixture(scope="module")
def feats() -> pd.DataFrame:
    raw = list(generate(load_synthetic_config(n_days=6), ["005930"], COSTS, CAL))
    bars = pd.concat([build_bars(d.ticks, d.orderbook, d.symbol, d.day, CAL) for d in raw], ignore_index=True)
    daily = pd.DataFrame([daily_summary(d.ticks, d.symbol, d.day) for d in raw])
    return compute_features(bars, daily, ST.features, 380)


def test_setups_respect_window_and_cooldown(feats: pd.DataFrame) -> None:
    ev = detect_setups(feats, ST.setups)
    assert not ev.empty
    wall = pd.to_datetime(ev["end_ts"], utc=True).dt.tz_convert("Asia/Seoul").dt.time
    assert ((wall >= ST.setups.entry_start) & (wall <= ST.setups.entry_end)).all()
    for _, g in ev.groupby(["day", "setup"]):
        assert (np.diff(g["bar_idx"].to_numpy()) >= ST.setups.cooldown_minutes).all()


def test_setups_have_no_future_leak(feats: pd.DataFrame) -> None:
    full = detect_setups(feats, ST.setups)
    cut = int(len(feats) * 0.6)
    part = detect_setups(feats.iloc[: cut + 1], ST.setups)
    pd.testing.assert_frame_equal(full[full["row"] <= cut].reset_index(drop=True), part)


def test_label_depends_only_on_bars_up_to_exit(feats: pd.DataFrame) -> None:
    ev = detect_setups(feats, ST.setups)
    lab = label_events(feats, ev, ST.labels, COSTS, CAL)
    assert not lab.empty
    r = lab.iloc[len(lab) // 2]
    f2 = feats.copy()
    after = f2.index > r.exit_row
    f2.loc[after, ["open", "high", "low", "close"]] = 99000
    lab2 = label_events(f2, ev[ev["row"] == r.row], ST.labels, COSTS, CAL)
    assert lab2.iloc[0].net_ret == r.net_ret and lab2.iloc[0].exit_row == r.exit_row


def test_label_entry_is_after_decision(feats: pd.DataFrame) -> None:
    lab = label_events(feats, detect_setups(feats, ST.setups), ST.labels, COSTS, CAL)
    assert (lab["entry_row"] == lab["row"] + 1).all()
    assert (lab["t_end"] > lab["end_ts"]).all()
    assert (lab["entry_price"] == [slipped_price(int(feats.at[e, "open"]), "buy", COSTS) for e in lab["entry_row"]]).all()


def test_min_upper_cost_mult_widens_target() -> None:
    lp = dataclasses.replace(LP, upper_atr=0.1, min_upper_cost_mult=2.0)
    upper, _ = barrier_prices(61300, 100.0, lp, COSTS)
    assert upper - 61300 >= 2.0 * 0.0056 * 61300 * 0.9
