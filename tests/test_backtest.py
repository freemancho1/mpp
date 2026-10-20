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
from mps.common.config import load_costs, load_market, load_risk_limits, load_strategy
from mps.common.costs import round_trip
from mps.common.timeutil import from_epoch_ns
from mps.features.bars import build_bars, daily_summary
from mps.features.features import compute_features
from mps.features.labels import label_events
from mps.models.setups import detect_setups

CAL_FC = TradingCalendar(load_market(), "15:15")   # 강제 청산을 쓰는 경우 (리스크 계층)
CAL = TradingCalendar(load_market(), None)         # 강제 청산 없음: 여러 날 보유
COSTS = load_costs()
LIMITS = load_risk_limits()
_ST = load_strategy()
# 가상 데이터 8일 안에서 대부분 완료되도록 일봉 창과 청산 폭을 좁힌다
ST = dataclasses.replace(
    _ST, features=dataclasses.replace(_ST.features, daily_atr_window=2, daily_ma_window=2),
    exits=dataclasses.replace(_ST.exits, hard_stop_atr=0.5, trail_atr=0.5, trail_min_pct=0.002,
                              breakeven_trigger_atr=0.3, tighten_trigger_atr=1.0, tighten_trail_atr=0.3))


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


def _run(feats, cands, daily, strategy=ST, limits=LIMITS, tmp=Path("/nonexistent/KILL"), cal=CAL):
    return run_backtest(feats, cands, daily, strategy, COSTS, limits, cal, tmp)


@pytest.mark.parametrize("cal", [CAL, CAL_FC])
def test_trades_match_labels(data, cal) -> None:
    # 백테스트(분봉 반복)와 라벨(scan_bars)은 같은 완료 기준이어야 한다
    feats, ev, daily = data
    res = _run(feats, _cands(ev), daily, cal=cal)
    done = res.trades[res.trades["exit_reason"] != "end_of_data"]
    assert not done.empty
    lab = label_events(feats, ev, ST.exits, COSTS, cal).set_index(["end_ts", "setup"])
    for t in done.itertuples():
        l = lab.loc[(t.decision_ts, t.setup)]
        assert t.entry_price == l.entry_price
        assert t.exit_reason == l.exit_reason
        assert t.exit_price == l.exit_price
        assert t.holding_minutes == l.holding_minutes and t.holding_days == l.holding_days
        assert t.net_ret == pytest.approx(l.net_ret, abs=2e-4)   # 라벨은 원 미만 절사 없음


def test_pnl_uses_round_trip_costs(data) -> None:
    feats, ev, daily = data
    tr = _run(feats, _cands(ev), daily).trades
    for t in tr.itertuples():
        rt = round_trip(int(t.entry_price), int(t.exit_price), int(t.qty), COSTS)
        assert t.net_pnl == rt.net_pnl and t.cost == rt.total_cost
        assert t.net_pnl == t.gross_pnl - t.cost


def test_daily_trade_limit_and_force_close_when_enabled(data) -> None:
    feats, ev, daily = data
    tr = _run(feats, _cands(ev), daily, cal=CAL_FC).trades
    assert (tr.groupby("day").size() <= LIMITS.max_trades_per_day).all()
    exit_times = [from_epoch_ns(int(x)) for x in tr["exit_ts"]]
    assert all(t <= CAL_FC.force_close_at(t.date()) for t in exit_times)
    assert (tr["holding_days"] == 1).all() and (tr["day"] == tr["exit_day"]).all()


def test_positions_carry_over_days_without_force_close(data) -> None:
    feats, ev, daily = data
    res = _run(feats, _cands(ev), daily)
    tr = res.trades
    assert (tr.groupby("day").size() <= LIMITS.max_trades_per_day).all()
    assert (tr["holding_days"] > 1).any() and (tr["exit_day"] > tr["day"]).any()
    assert "force_close" not in set(tr["exit_reason"])
    # 거래는 날짜를 넘어서도 겹치지 않는다 (동시 보유 1)
    g = tr.sort_values("entry_ts")
    assert (g["entry_ts"].to_numpy()[1:] >= g["exit_ts"].to_numpy()[:-1]).all()
    # 보유 상태로 마감한 날의 평가손익이 기록된다
    carried = tr[tr["exit_day"] > tr["day"]].iloc[0]
    assert carried["day"] in res.unrealized.index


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
    losses = tr[tr["net_pnl"] < 0]
    assert not losses.empty
    for _, loss in losses.iterrows():
        # 손실이 확정된 날(청산일)에는 그 뒤로 새로 진입하지 않는다
        later = tr[(tr["day"] == loss["exit_day"]) & (tr["entry_ts"] > loss["exit_ts"])]
        assert later.empty


def test_kill_switch_blocks_backtest_entries(data, tmp_path: Path) -> None:
    feats, ev, daily = data
    kill = tmp_path / "KILL"
    kill.write_text("")
    assert run_backtest(feats, _cands(ev), daily, ST, COSTS, LIMITS, CAL, kill).trades.empty


def test_summarize_numbers() -> None:
    days = [pd.Timestamp("2026-10-19"), pd.Timestamp("2026-10-20"), pd.Timestamp("2026-10-21")]
    tr = pd.DataFrame({"day": [days[0], days[0], days[1]], "exit_day": [days[0], days[0], days[2]],
                       "net_pnl": [1000, -500, 2000], "net_ret": [0.01, -0.005, 0.02],
                       "holding_minutes": [10, 20, 400], "holding_days": [1, 1, 2], "cost": [10, 10, 10],
                       "exit_reason": ["trail", "stop", "end_of_data"]})
    m = summarize(tr, days, capital=100_000)
    assert m["net_pnl"] == 2500 and m["n_trades"] == 3 and m["n_end_of_data"] == 1
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(3000 / 500)
    assert m["max_drawdown"] == 0.0               # 일별 손익 500, 0, 2000 → 낙폭 없음
    m2 = summarize(tr.assign(net_pnl=[-1000, 0, 500]), days, capital=100_000)
    assert m2["max_drawdown"] == pytest.approx(0.01)
    empty = summarize(tr.iloc[0:0], days, capital=100_000)
    assert empty["n_trades"] == 0 and empty["net_pnl"] == 0
    # 평가손익: 둘째 날 보유 중 −3000 이면 실현 손익만으로는 안 보이는 낙폭이 잡힌다
    m3 = summarize(tr, days, capital=100_000, unrealized=pd.Series({days[1]: -3000.0}))
    assert m3["max_drawdown"] == pytest.approx(0.03) and m3["exposure"] == pytest.approx(1 / 3)
    assert m3["net_pnl"] == 2500
