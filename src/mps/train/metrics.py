"""성과 지표: 백테스트 거래·날마다 손익에서 순손익, 낙폭, 손익비, 승률 등을 계산한다.

- 통계 모듈(stats)이 나중에 같은 함수를 가져다 쓴다 (모의투자 거래 기록에도 같은 정의를 쓰려고)
- 파일·DB 를 읽거나 쓰지 않는다
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 연 환산에 쓰는 한 해 거래일 수 (KRX 대략값)
TRADING_DAYS_PER_YEAR = 250


def performance(trades: pd.DataFrame, daily: pd.DataFrame, capital: int, min_win_return: float) -> dict[str, float]:
    """출력: 지표 dict (금액은 원, 비율은 소수). 거래가 없으면 거래 수 0 과 날짜 수만.

    - win_rate: 순수익률 > min_win_return 인 거래 비율 (라벨 승리 기준과 같다)
    - profit_factor: 이익 거래 합 / 손실 거래 합의 절댓값 (손실이 없으면 inf)
    - max_drawdown: 날마다 누적 손익의 고점 대비 최대 하락 (원, 양수), max_drawdown_rate 는 운용자금 대비
    - sharpe: 날마다 손익 / 운용자금 의 평균 / 표준편차 × √250
    """
    days = len(daily)
    result: dict[str, float] = {"days": float(days), "trades": float(len(trades))}
    if trades.empty:
        result.update(net_pnl=0.0, return_rate=0.0)
        return result
    pnl = trades["net_pnl"].astype(float)
    wins, losses = pnl[pnl > 0].sum(), pnl[pnl < 0].sum()
    curve = daily["net_pnl"].astype(float).cumsum()
    drawdown = float((curve.cummax().clip(lower=0) - curve).max())
    day_returns = daily["net_pnl"].astype(float) / capital
    std = float(day_returns.std(ddof=0))
    result.update(
        net_pnl=float(pnl.sum()),
        return_rate=float(pnl.sum() / capital),
        win_rate=float((trades["net_ret"] > min_win_return).mean()),
        avg_net_ret=float(trades["net_ret"].mean()),
        profit_factor=float(wins / -losses) if losses < 0 else float("inf"),
        max_drawdown=drawdown,
        max_drawdown_rate=drawdown / capital,
        sharpe=float(day_returns.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR)) if std > 0 else float("nan"),
        trades_per_day=float(len(trades) / days) if days else float("nan"),
    )
    for reason, share in trades["exit_reason"].value_counts(normalize=True).items():
        result[f"exit_{reason}"] = float(share)
    return result
