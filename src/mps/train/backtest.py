"""백테스트: 시험 구간 예측으로 하루씩 시간 순서대로 사고팔아 원 단위 손익을 계산한다.

- 입력: model.walk_forward_predict 출력 (후보 행 + 라벨의 진입·청산 칸·체결가 + exp_ret)
- 진입 판단: exp_ret > strategy.entry.min_expected_return. 같은 칸이면 exp_ret 큰 것부터
- 계좌 규칙 (config/train.yaml backtest, 리셋 전 risk_limits.yaml 기본값. 실제 한도는 거래 모듈에서 사람이 정한다)
  - 수량 = 운용자금 × risk_per_trade_rate / (진입가 − 초기 손절가), 정수 주 내림. 운용자금 / 진입가 이하
  - 체결 참여율: 진입 분봉 거래량 × max_participation_rate 이하 (거래량 0 인 분봉은 살 수 없다). 매도는 다 체결된다고 본다
  - 하루 max_trades_per_day 회, 동시 보유 max_concurrent_positions, 같은 종목 중복 보유 없음
  - 당일 실현손실 ≥ 운용자금 × daily_loss_limit_rate 이거나 연속 손실이 max_consecutive_losses 면 그날 새 진입 중단
    - 순수익률이 0 이상 min_win_return 이하인 거래는 중립 (연속 손실을 늘리지도 끊지도 않는다, 2026-10-22 결정)
- 시간 순서: 진입 칸 시작 전에 끝난(청산 칸 < 진입 칸) 포지션만 실현된 것으로 본다
- 운용자금은 고정 (복리 없음). 손익은 common.costs.round_trip (수수료·거래세 원 미만 절사)
- 파일·DB 를 읽거나 쓰지 않는다 (거래 기록 저장은 scripts/train.py 가 저장소로 한다)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mps.common.costs import Costs, round_trip
from mps.train.settings import BacktestParams, Strategy

TRADE_COLUMNS: tuple[str, ...] = ("fold", "symbol", "date", "slot", "entry_slot", "exit_slot", "entry_price",
                                  "exit_price", "qty", "net_pnl", "net_ret", "exit_reason", "exp_ret")


@dataclass
class _DayState:
    trades: int = 0
    realized: int = 0
    halted: bool = False
    open_positions: list[dict] = field(default_factory=list)


def run_backtest(predictions: pd.DataFrame, strategy: Strategy, costs: Costs,
                 params: BacktestParams) -> tuple[pd.DataFrame, pd.DataFrame]:
    """출력: (거래 표 TRADE_COLUMNS, 날마다 손익 표 date·net_pnl·trades). 날짜는 시험 구간 거래일 전부."""
    trades: list[dict] = []
    daily: list[dict] = []
    consecutive_losses = 0     # 날을 넘겨 이어지지 않는다 (당일 중단 규칙)
    if predictions.empty:
        return pd.DataFrame(columns=list(TRADE_COLUMNS)), pd.DataFrame(columns=["date", "net_pnl", "trades"])
    wanted = predictions[predictions["exp_ret"] > strategy.entry.min_expected_return]
    wanted = wanted.sort_values(["date", "slot", "exp_ret"], ascending=[True, True, False])
    by_day = {day: group for day, group in wanted.groupby("date", sort=True)}
    for day in sorted(predictions["date"].unique()):
        state = _DayState()
        consecutive_losses = 0
        for row in (by_day[day].itertuples(index=False) if day in by_day else []):
            consecutive_losses = _realize_until(state, row.entry_slot, strategy, params, consecutive_losses, trades)
            if state.halted or state.trades >= params.max_trades_per_day:
                continue
            if len(state.open_positions) >= params.max_concurrent_positions:
                continue
            if any(position["symbol"] == row.symbol for position in state.open_positions):
                continue
            qty = _quantity(row, strategy, costs, params)
            if qty < 1:
                continue
            trip = round_trip(int(row.entry_price), int(row.exit_price), qty, costs)
            state.trades += 1
            state.open_positions.append({
                "fold": row.fold, "symbol": row.symbol, "date": day, "slot": row.slot,
                "entry_slot": row.entry_slot, "exit_slot": row.exit_slot, "entry_price": int(row.entry_price),
                "exit_price": int(row.exit_price), "qty": qty, "net_pnl": trip.net_pnl,
                "net_ret": trip.net_return, "exit_reason": row.exit_reason, "exp_ret": float(row.exp_ret)})
        _realize_until(state, 10**9, strategy, params, consecutive_losses, trades)
        daily.append({"date": day, "net_pnl": state.realized, "trades": state.trades})
    return pd.DataFrame(trades, columns=list(TRADE_COLUMNS)), pd.DataFrame(daily)


def _quantity(row, strategy: Strategy, costs: Costs, params: BacktestParams) -> int:  # noqa: ANN001
    """손절 기준 수량 (정수 주). 손절 폭이 없거나 진입 분봉 거래량이 0 이면 0."""
    atr_won = float(row.atr_rate) * float(row.prev_close)
    stop_width = strategy.exits.hard_stop_atr * atr_won
    if not np.isfinite(stop_width) or stop_width <= 0:
        return 0
    by_risk = int(params.trading_capital * params.risk_per_trade_rate // stop_width)
    by_cash = int(params.trading_capital // row.entry_price)
    # 진입 분봉 거래량의 일정 비율까지만 체결된다고 본다 (거래량 0 이면 체결 없음)
    by_volume = int(np.floor(float(row.entry_volume) * costs.max_participation_rate))
    return max(0, min(by_risk, by_cash, by_volume))


def _realize_until(state: _DayState, entry_slot: int, strategy: Strategy, params: BacktestParams,
                   consecutive_losses: int, trades: list[dict]) -> int:
    """entry_slot 전에 끝난 포지션을 청산 순서대로 실현하고 중단 규칙을 갱신한다. 출력: 연속 손실 수."""
    closing = sorted((p for p in state.open_positions if p["exit_slot"] < entry_slot), key=lambda p: p["exit_slot"])
    for position in closing:
        state.open_positions.remove(position)
        state.realized += position["net_pnl"]
        trades.append(position)
        if position["net_ret"] < 0:
            consecutive_losses += 1
        elif position["net_ret"] > strategy.entry.min_win_return:
            consecutive_losses = 0
        # 0 이상 min_win_return 이하: 중립 (본전 청산이 연속 손실을 끊지 않게)
        if (consecutive_losses >= params.max_consecutive_losses
                or state.realized <= -params.daily_loss_limit_rate * params.trading_capital):
            state.halted = True
    return consecutive_losses
