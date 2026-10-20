"""백테스트 성과 지표. 금액 원, 비율 소수."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def daily_pnl(trades: pd.DataFrame, days: list[pd.Timestamp]) -> pd.Series:
    """거래일별 실현 순손익(원, 청산일 기준). 거래가 없는 날은 0."""
    idx = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in days))
    if trades.empty:
        return pd.Series(0.0, index=idx)
    s = trades.groupby(pd.to_datetime(trades["exit_day"]))["net_pnl"].sum()
    return s.reindex(idx, fill_value=0).astype(float)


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
    pnl = daily_pnl(trades, days)
    ur = (unrealized.reindex(pnl.index, fill_value=0.0).astype(float) if unrealized is not None
          else pd.Series(0.0, index=pnl.index))
    equity = capital + pnl.cumsum() + ur
    peak = np.maximum.accumulate(np.concatenate([[capital], equity.to_numpy()]))[1:]
    mdd = float(((peak - equity.to_numpy()) / capital).max()) if len(equity) else 0.0
    rets = equity.diff().fillna(equity.iloc[0] - capital) / capital if len(equity) else pnl
    sd = float(rets.std(ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float(rets.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0
    n = int(len(trades))
    wins = trades["net_pnl"] > 0 if n else pd.Series(dtype=bool)
    gp = float(trades.loc[wins, "net_pnl"].sum()) if n else 0.0
    gl = float(-trades.loc[~wins, "net_pnl"].sum()) if n else 0.0
    return {
        "n_days": len(days),
        "net_pnl": float(pnl.sum()),
        "return_on_capital": float(pnl.sum() / capital),
        "n_trades": n,
        "trades_per_day": n / len(days) if days else 0.0,
        "win_rate": float(wins.mean()) if n else float("nan"),
        "avg_net_ret": float(trades["net_ret"].mean()) if n else float("nan"),
        "profit_factor": gp / gl if gl > 0 else (float("inf") if gp > 0 else float("nan")),
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "avg_holding_minutes": float(trades["holding_minutes"].mean()) if n else float("nan"),
        "avg_holding_days": float(trades["holding_days"].mean()) if n else float("nan"),
        "exposure": float(len(unrealized.index.intersection(pnl.index)) / len(pnl)) if unrealized is not None
        and len(pnl) else 0.0,
        "n_end_of_data": int((trades["exit_reason"] == "end_of_data").sum()) if n else 0,
        "total_cost": float(trades["cost"].sum()) if n else 0.0,
        "n_configs_tested": int(n_configs_tested),
    }
