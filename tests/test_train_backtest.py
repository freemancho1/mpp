"""train/backtest.py 와 train/metrics.py: 수량·비용, 하루 한도, 동시 보유, 참여율, 중단 규칙, 지표."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pandas as pd
import pytest

from mps.common.costs import load_costs, round_trip
from mps.train.backtest import run_backtest
from mps.train.metrics import performance
from mps.train.settings import load_strategy, load_train_settings

DAY = dt.date(2026, 3, 3)


def cand(slot: int, exit_slot: int, exit_price: int, symbol: str = "AAA", exp_ret: float = 0.002,
         entry_volume: int = 100_000, day: dt.date = DAY, entry_price: int = 10_000) -> dict:
    net = (exit_price * (1 - 0.00215) - entry_price * 1.00015) / entry_price
    return {"fold": 0, "symbol": symbol, "date": day, "slot": slot, "entry_slot": slot + 1, "exit_slot": exit_slot,
            "entry_price": entry_price, "exit_price": exit_price, "entry_volume": entry_volume,
            "exit_reason": "trail", "net_ret": net, "label": int(net > 0.001), "exp_ret": exp_ret,
            "atr_rate": 0.03, "prev_close": 10_000}


@pytest.fixture
def parts():
    return load_strategy(), load_costs(), load_train_settings().backtest


def test_quantity_and_pnl(parts) -> None:
    strategy, costs, params = parts
    trades, daily = run_backtest(pd.DataFrame([cand(100, 150, 10_200)]), strategy, costs, params)
    # 수량 = 1,000만 × 0.2% / (0.5 × 0.03 × 10,000 = 150원) = 133주
    assert trades.iloc[0]["qty"] == 133
    assert trades.iloc[0]["net_pnl"] == round_trip(10_000, 10_200, 133, costs).net_pnl
    assert daily.iloc[0]["net_pnl"] == trades.iloc[0]["net_pnl"]


def test_threshold_participation_and_volume(parts) -> None:
    strategy, costs, params = parts
    rows = [cand(100, 110, 10_100, exp_ret=0.0001),                    # 기대수익 기준 미달
            cand(120, 130, 10_100, symbol="BBB", entry_volume=0),       # 거래량 0 분봉은 살 수 없다
            cand(140, 150, 10_100, symbol="CCC", entry_volume=300)]     # 참여율 20% → 60주
    trades, _ = run_backtest(pd.DataFrame(rows), strategy, costs, params)
    assert list(trades["symbol"]) == ["CCC"] and trades.iloc[0]["qty"] == 60


def test_concurrency_and_daily_trade_limit(parts) -> None:
    strategy, costs, params = parts
    rows = [cand(100, 200, 10_200),
            cand(150, 160, 10_200, symbol="BBB"),          # AAA 보유 중(동시 보유 1) → 건너뜀
            cand(210, 220, 10_200, symbol="BBB"),
            cand(230, 240, 10_200, symbol="CCC"),
            cand(250, 260, 10_200, symbol="DDD")]           # 하루 3회를 넘는다
    trades, daily = run_backtest(pd.DataFrame(rows), strategy, costs, params)
    assert list(trades["slot"]) == [100, 210, 230]
    assert daily.iloc[0]["trades"] == 3


def test_consecutive_losses_halt_and_neutral(parts) -> None:
    strategy, costs, params = parts
    params = dataclasses.replace(params, max_trades_per_day=10)
    rows = [cand(100, 110, 9_900),               # 손실 1
            cand(120, 130, 10_030, symbol="B"),  # 0 ≤ 순수익률 ≤ 0.1%: 중립 (연속 손실을 끊지 않는다)
            cand(140, 150, 9_900, symbol="C"),   # 손실 2 → 그날 중단
            cand(160, 170, 10_500, symbol="D")]
    trades, _ = run_backtest(pd.DataFrame(rows), strategy, costs, params)
    assert 0 <= trades.iloc[1]["net_ret"] <= strategy.entry.min_win_return
    assert list(trades["symbol"]) == ["AAA", "B", "C"]
    # 다음 날은 다시 시작한다
    rows.append(cand(100, 110, 10_500, symbol="E", day=DAY + dt.timedelta(days=1)))
    trades, daily = run_backtest(pd.DataFrame(rows), strategy, costs, params)
    assert list(trades["symbol"]) == ["AAA", "B", "C", "E"] and len(daily) == 2


def test_daily_loss_limit(parts) -> None:
    strategy, costs, params = parts
    params = dataclasses.replace(params, max_consecutive_losses=99, max_trades_per_day=10)
    # 거래당 133주 × 약 −850원 ≈ −11.3만 원. 일일 손실 한도 10만 원 → 첫 손실 뒤 중단
    rows = [cand(100, 110, 9_200), cand(120, 130, 10_500, symbol="B")]
    trades, _ = run_backtest(pd.DataFrame(rows), strategy, costs, params)
    assert list(trades["symbol"]) == ["AAA"]


def test_performance_metrics(parts) -> None:
    strategy, costs, params = parts
    trades = pd.DataFrame({"net_pnl": [100, -50, 30], "net_ret": [0.01, -0.005, 0.0005],
                           "exit_reason": ["trail", "stop", "breakeven"]})
    daily = pd.DataFrame({"date": [1, 2, 3], "net_pnl": [100, -50, 30]})
    result = performance(trades, daily, 10_000, 0.001)
    assert result["net_pnl"] == 80 and result["trades"] == 3
    assert result["win_rate"] == pytest.approx(1 / 3)
    assert result["profit_factor"] == pytest.approx(130 / 50)
    assert result["max_drawdown"] == 50 and result["max_drawdown_rate"] == pytest.approx(0.005)
    assert performance(trades.iloc[0:0], daily, 10_000, 0.001)["trades"] == 0
