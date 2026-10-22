"""백테스트 성과 지표. 금액 원, 비율 소수."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# 연환산에 쓰는 1년 거래일 수
_TRADING_DAYS_PER_YEAR = 252


def daily_pnl(trades: pd.DataFrame, days: list[pd.Timestamp]) -> pd.Series:
    """거래일별 실현 순손익(원, 청산일 기준). 거래가 없는 날은 0."""
    day_index = pd.DatetimeIndex(sorted(pd.Timestamp(day) for day in days))
    if trades.empty:
        return pd.Series(0.0, index=day_index)
    # 손익은 "판 날" 에 실현된다 (여러 날 보유해도 청산일 하루에 몰린다)
    pnl_by_exit_day = trades.groupby(pd.to_datetime(trades["exit_day"]))["net_pnl"].sum()
    return pnl_by_exit_day.reindex(day_index, fill_value=0).astype(float)


def summarize(trades: pd.DataFrame, days: list[pd.Timestamp], capital: int, n_configs_tested: int = 1,
              unrealized: pd.Series | None = None) -> dict[str, float]:
    """지표 요약.

    입력: trades (TRADE_COLUMNS), days (시뮬레이션한 거래일), capital (운용자금, 원),
          n_configs_tested (이 결과를 고르기까지 시험한 설정 수. 과최적화 할인 판단용으로 기록만 한다),
          unrealized (보유 상태로 마감한 거래일 → 평가손익, 원. 있으면 평가 자산 기준으로 낙폭·샤프를 계산)
    출력: dict
      net_pnl(원), return_on_capital, n_trades, trades_per_day, win_rate, avg_net_ret, profit_factor,
      sharpe(일별 평가 자산 변화, 연환산 √252), max_drawdown(평가 자산 기준, 운용자금 대비),
      avg_holding_minutes(장중 분봉 수), avg_holding_days, exposure(보유 상태로 마감한 거래일 비율),
      n_end_of_data(데이터 끝까지 청산되지 않은 거래), total_cost(원)
    """
    realized_by_day = daily_pnl(trades, days)
    # 그날 마감에 보유 중이었다면 그 평가손익 (없으면 0)
    unrealized_by_day = (unrealized.reindex(realized_by_day.index, fill_value=0.0).astype(float)
                         if unrealized is not None else pd.Series(0.0, index=realized_by_day.index))
    # 평가 자산 = 운용자금 + 누적 실현손익 + 그날 평가손익
    equity = capital + realized_by_day.cumsum() + unrealized_by_day
    # 최대 낙폭: 지금까지 최고 자산(시작 자산 포함)에서 얼마나 내려왔나, 운용자금 대비
    running_peak = np.maximum.accumulate(np.concatenate([[capital], equity.to_numpy()]))[1:]
    max_drawdown = float(((running_peak - equity.to_numpy()) / capital).max()) if len(equity) else 0.0
    # 일별 수익률 = 평가 자산 변화 ÷ 운용자금 (첫날은 시작 자산 대비)
    daily_returns = (equity.diff().fillna(equity.iloc[0] - capital) / capital if len(equity)
                     else realized_by_day)
    daily_std = float(daily_returns.std(ddof=1)) if len(daily_returns) > 1 else 0.0
    # 샤프 비율 (무위험 수익률 0, 연환산)
    sharpe = float(daily_returns.mean() / daily_std * math.sqrt(_TRADING_DAYS_PER_YEAR)) if daily_std > 0 else 0.0
    n_trades = int(len(trades))
    # 승리 = 비용 후 순손익 > 0 인 거래 (라벨의 min_win_return 기준과 다르다: 통계는 실제 손익 부호로 센다)
    is_win = trades["net_pnl"] > 0 if n_trades else pd.Series(dtype=bool)
    gross_profit = float(trades.loc[is_win, "net_pnl"].sum()) if n_trades else 0.0
    gross_loss = float(-trades.loc[~is_win, "net_pnl"].sum()) if n_trades else 0.0
    # 보유한 채 마감한 날의 비율 (당일 청산이면 청산 실패가 없는 한 0)
    exposure = (float(len(unrealized.index.intersection(realized_by_day.index)) / len(realized_by_day))
                if unrealized is not None and len(realized_by_day) else 0.0)
    return {
        "n_days": len(days),
        "net_pnl": float(realized_by_day.sum()),
        "return_on_capital": float(realized_by_day.sum() / capital),
        "n_trades": n_trades,
        "trades_per_day": n_trades / len(days) if days else 0.0,
        "win_rate": float(is_win.mean()) if n_trades else float("nan"),
        "avg_net_ret": float(trades["net_ret"].mean()) if n_trades else float("nan"),
        # 손익비(PF) = 이긴 거래 이익 합 ÷ 진 거래 손실 합. 1 보다 커야 남는다
        "profit_factor": (gross_profit / gross_loss if gross_loss > 0
                          else (float("inf") if gross_profit > 0 else float("nan"))),
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "avg_holding_minutes": float(trades["holding_minutes"].mean()) if n_trades else float("nan"),
        "avg_holding_days": float(trades["holding_days"].mean()) if n_trades else float("nan"),
        "exposure": exposure,
        "n_end_of_data": int((trades["exit_reason"] == "end_of_data").sum()) if n_trades else 0,
        "total_cost": float(trades["cost"].sum()) if n_trades else 0.0,
        # 여러 설정을 시험해 가장 좋은 것을 고를수록 우연히 좋은 결과일 가능성이 커진다 (기록해 두고 할인해서 본다)
        "n_configs_tested": int(n_configs_tested),
    }
