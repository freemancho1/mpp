"""백테스트 시뮬레이터·지표 테스트."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mps.backtest.metrics import summarize
from mps.backtest.simulator import run_backtest
from mps.collect.synthetic import generate, load_synthetic_config
from mps.common.calendar import TradingCalendar
from mps.common.config import load_costs, load_risk_limits, load_strategy
from mps.common.costs import round_trip
from mps.common.timeutil import from_epoch_ns
from mps.features.bars import build_bars, daily_summary
from mps.features.features import compute_features
from mps.features.labels import label_events
from mps.models.setups import detect_setups

CAL = TradingCalendar.from_config()
COSTS = load_costs()
LIMITS = load_risk_limits()
ST = load_strategy()
NO_TRAIL = dataclasses.replace(ST, exits=dataclasses.replace(ST.exits, trailing_atr=0.0, breakeven_trigger_atr=0.0))


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = list(generate(load_synthetic_config(n_days=8), ["005930"], COSTS, CAL))
    bars = pd.concat([build_bars(d.ticks, d.orderbook, d.symbol, d.day, CAL) for d in raw], ignore_index=True)
    daily = pd.DataFrame([daily_summary(d.ticks, d.symbol, d.day) for d in raw])
    feats = compute_features(bars, daily, ST.features, 380)
    ev = detect_setups(feats, ST.setups)
    return feats, ev, daily


def _cands(ev: pd.DataFrame, p: float = 0.9, e: float = 0.01) -> pd.DataFrame:
    return ev.assign(p_win=p, exp_ret=e)


def _run(feats, cands, daily, strategy=NO_TRAIL, limits=LIMITS, tmp=Path("/nonexistent/KILL")):
    return run_backtest(feats, cands, daily, strategy, COSTS, limits, CAL, tmp)


def test_trades_match_labels_without_trailing(data) -> None:
    feats, ev, daily = data
    res = _run(feats, _cands(ev), daily)
    assert not res.trades.empty
    lab = label_events(feats, ev, NO_TRAIL.labels, COSTS, CAL).set_index(["end_ts", "setup"])
    for t in res.trades.itertuples():
        l = lab.loc[(t.decision_ts, t.setup)]
        assert t.entry_price == l.entry_price
        assert t.exit_reason == l.exit_reason
        assert t.exit_price == l.exit_price
        assert t.net_ret == pytest.approx(l.net_ret, abs=2e-4)   # 라벨은 원 미만 절사 없음


def test_pnl_uses_round_trip_costs(data) -> None:
    feats, ev, daily = data
    tr = _run(feats, _cands(ev), daily).trades
    for t in tr.itertuples():
        rt = round_trip(int(t.entry_price), int(t.exit_price), int(t.qty), COSTS)
        assert t.net_pnl == rt.net_pnl and t.cost == rt.total_cost
        assert t.net_pnl == t.gross_pnl - t.cost


def test_daily_trade_limit_and_force_close(data) -> None:
    feats, ev, daily = data
    tr = _run(feats, _cands(ev), daily, strategy=ST).trades
    assert (tr.groupby("day").size() <= LIMITS.max_trades_per_day).all()
    exit_times = [from_epoch_ns(int(x)) for x in tr["exit_ts"]]
    assert all(t <= CAL.force_close_at(t.date()) for t in exit_times)
    # 같은 날 거래는 겹치지 않는다 (동시 보유 1)
    for _, g in tr.groupby("day"):
        g = g.sort_values("entry_ts")
        assert (g["entry_ts"].to_numpy()[1:] >= g["exit_ts"].to_numpy()[:-1]).all()


def test_volume_participation_cap(data) -> None:
    feats, ev, daily = data
    tr = _run(feats, _cands(ev), daily).trades
    f = feats.reset_index(drop=True)
    for t in tr.itertuples():
        e = int(np.flatnonzero(f["end_ts"].to_numpy() == t.decision_ts)[0]) + 1
        assert t.qty <= int(np.floor(f.at[e, "volume"] * COSTS.max_participation_rate))


def test_meta_filter_blocks_low_expected_return(data) -> None:
    feats, ev, daily = data
    assert _run(feats, _cands(ev, e=ST.entry.min_expected_return), daily).trades.empty
    assert _run(feats, _cands(ev, e=-0.01), daily).trades.empty


def test_consecutive_losses_stop_the_day(data) -> None:
    feats, ev, daily = data
    lim = dataclasses.replace(LIMITS, max_trades_per_day=50, max_consecutive_losses=1)
    tr = _run(feats, _cands(ev), daily, limits=lim).trades
    for _, g in tr.groupby("day"):
        g = g.sort_values("entry_ts")
        losses = (g["net_pnl"] < 0).to_numpy()
        if losses.any():
            assert losses.argmax() == len(g) - 1      # 첫 손실 이후 그날 거래 없음


def test_kill_switch_blocks_backtest_entries(data, tmp_path: Path) -> None:
    feats, ev, daily = data
    kill = tmp_path / "KILL"
    kill.write_text("")
    assert run_backtest(feats, _cands(ev), daily, NO_TRAIL, COSTS, LIMITS, CAL, kill).trades.empty


def test_summarize_numbers() -> None:
    days = [pd.Timestamp("2026-10-19"), pd.Timestamp("2026-10-20"), pd.Timestamp("2026-10-21")]
    tr = pd.DataFrame({"day": [days[0], days[0], days[2]], "net_pnl": [1000, -500, 2000],
                       "net_ret": [0.01, -0.005, 0.02], "holding_minutes": [10, 20, 30], "cost": [10, 10, 10]})
    m = summarize(tr, days, capital=100_000)
    assert m["net_pnl"] == 2500 and m["n_trades"] == 3
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(3000 / 500)
    assert m["max_drawdown"] == 0.0               # 일별 손익 500, 0, 2000 → 낙폭 없음
    m2 = summarize(tr.assign(net_pnl=[-1000, 0, 500]), days, capital=100_000)
    assert m2["max_drawdown"] == pytest.approx(0.01)
    empty = summarize(tr.iloc[0:0], days, capital=100_000)
    assert empty["n_trades"] == 0 and empty["net_pnl"] == 0
