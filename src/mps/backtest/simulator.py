"""비용 반영 분봉 백테스트 시뮬레이터 (롱 전용, 당일 청산).

흐름 (분봉 j 의 끝 = 결정 시각)
1. 보유 중이면 분봉 j 에서 청산 여부를 본다 (ExitPlan.check_bar). 청산 없으면 손절가를 올린다
2. 보유하지 않았으면 분봉 j 에 결정된 후보 중 하나를 고른다 (choose_candidate)
3. RiskManager.check_entry 로 한도를 확인하고, position_size 로 수량을 정한다
4. 분봉 j+1 시가 + 슬리피지로 진입한다
   - 체결 가능성: 수량 ≤ floor(분봉 j+1 거래량 × max_participation_rate). 0 이면 진입하지 않는다
   - 시가가 상한가면 매수 체결 불가로 본다
5. 청산가에도 슬리피지를 반영하고, 손익은 round_trip(원 미만 절사)으로 계산한다
   - 청산 기준가가 하한가 이하이면 매도 체결 불가로 보고 다음 분봉으로 미룬다
   - 청산 수량의 체결 가능성은 따로 제한하지 않는다 (한계: 부분 청산은 모델링하지 않음)

리스크 로직은 mps.execution.risk.RiskManager 를 그대로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, RiskLimits, Strategy
from mps.common.costs import round_trip, slipped_price
from mps.common.ticks import price_limits
from mps.common.timeutil import from_epoch_ns
from mps.execution.exits import ExitPlan
from mps.execution.risk import RiskManager
from mps.features.labels import force_close_bar_idx
from mps.models.decision import choose_candidate

TRADE_COLUMNS: list[str] = ["symbol", "day", "setup", "decision_ts", "entry_ts", "exit_ts", "qty", "entry_price",
                            "exit_price", "exit_reason", "gross_pnl", "cost", "net_pnl", "net_ret", "p_win",
                            "exp_ret", "holding_minutes"]


@dataclass(frozen=True)
class BacktestResult:
    """백테스트 결과. trades: TRADE_COLUMNS, decisions: 후보별 판정 기록."""

    trades: pd.DataFrame
    decisions: pd.DataFrame


def run_backtest(
    features: pd.DataFrame,
    candidates: pd.DataFrame,
    daily: pd.DataFrame | None,
    strategy: Strategy,
    costs: Costs,
    limits: RiskLimits,
    calendar: TradingCalendar,
    kill_switch_path: Path,
    days: list[pd.Timestamp] | None = None,
) -> BacktestResult:
    """분봉 백테스트를 돌린다 (단일 종목 기준. 여러 종목은 종목별로 따로 돌린다).

    입력
      features: compute_features 출력 (한 종목)
      candidates: 이벤트 + 예측 (row, symbol, day, end_ts, setup, p_win, exp_ret)
      daily: 일봉 요약 (가격제한폭 기준용 전일 종가). None 이면 가격제한을 적용하지 않는다
      days: 시뮬레이션할 거래일 (None 이면 candidates 에 있는 모든 날)
    출력: BacktestResult
    """
    f = features.reset_index(drop=True)
    risk = RiskManager(limits, calendar, kill_switch_path)
    last_idx = force_close_bar_idx(calendar)
    table = costs.tick_size_table
    prev_close = _prev_close_map(daily)
    pnl_total = 0

    cand_by_row = {r: g for r, g in candidates.groupby("row")} if not candidates.empty else {}
    sim_days = days if days is not None else sorted(pd.to_datetime(candidates["day"]).unique())
    day_col = pd.to_datetime(f["day"]).to_numpy()

    trades, decisions = [], []
    for day in sim_days:
        rows = np.flatnonzero(day_col == np.datetime64(pd.Timestamp(day)))
        if rows.size == 0:
            continue
        symbol = str(f.at[rows[0], "symbol"])
        pc = prev_close.get((symbol, pd.Timestamp(day)))
        lower, upper = price_limits(pc, costs.price_limit_rate, table) if pc else (0, 10**12)

        plan: ExitPlan | None = None
        pos: dict[str, object] = {}
        for j in rows:
            o, h, lo, c = (int(f.at[j, k]) for k in ("open", "high", "low", "close"))
            b = int(f.at[j, "bar_idx"])
            end_ts = int(f.at[j, "end_ts"])
            now = from_epoch_ns(end_ts)

            if plan is not None:
                hit = plan.check_bar(b, o, h, lo, c)
                if hit is not None and hit[0] <= lower and b < last_idx:
                    hit = None  # 하한가 매도 체결 불가 → 다음 분봉
                if hit is not None:
                    exit_fill = max(slipped_price(hit[0], "sell", costs), lower)
                    rt = round_trip(int(pos["entry_price"]), exit_fill, int(pos["qty"]), costs)
                    risk.record_exit(now, rt.net_pnl)
                    pnl_total += rt.net_pnl
                    trades.append({**pos, "exit_ts": end_ts, "exit_price": exit_fill, "exit_reason": hit[1],
                                   "gross_pnl": rt.gross_pnl, "cost": rt.total_cost, "net_pnl": rt.net_pnl,
                                   "net_ret": rt.net_return, "holding_minutes": b - plan.entry_bar_idx + 1})
                    plan, pos = None, {}
                else:
                    plan.update_after_bar(h, costs)
                    continue  # 보유 중에는 새 진입을 보지 않는다 (동시 보유 1)

            cands = cand_by_row.get(j)
            if cands is None:
                continue
            pick = choose_candidate(cands, strategy.entry)
            dec = risk.check_entry(now, symbol, set()) if pick is not None else None
            for idx, cr in cands.iterrows():
                decisions.append({"end_ts": end_ts, "setup": cr["setup"], "p_win": cr["p_win"],
                                  "exp_ret": cr["exp_ret"], "picked": idx == pick,
                                  "risk": dec.reason if (dec is not None and idx == pick) else ""})
            if pick is None or dec is None:
                continue
            chosen = cands.loc[pick]
            if not dec.allowed or j + 1 >= len(f) or day_col[j + 1] != day_col[j] or int(f.at[j + 1, "bar_idx"]) > last_idx:
                continue
            e = j + 1
            e_open = int(f.at[e, "open"])
            if e_open >= upper:
                continue  # 상한가 매수 체결 불가
            entry_fill = min(slipped_price(e_open, "buy", costs), upper)
            atr = float(f.at[j, "atr"])
            if not np.isfinite(atr):
                continue
            plan_new = ExitPlan.create(entry_fill, atr, int(f.at[e, "bar_idx"]), strategy.labels, strategy.exits,
                                       costs, last_idx)
            cash = limits.trading_capital + pnl_total
            qty = risk.position_size(entry_fill, plan_new.stop, float(chosen["p_win"]), cash, costs)
            vol_cap = int(np.floor(int(f.at[e, "volume"]) * costs.max_participation_rate))
            qty = min(qty, vol_cap)
            if qty <= 0:
                continue
            risk.record_entry(now)
            plan = plan_new
            pos = {"symbol": symbol, "day": pd.Timestamp(day), "setup": chosen["setup"], "decision_ts": end_ts,
                   "entry_ts": end_ts,  # 분봉 j 끝 = 분봉 j+1 시작
                   "qty": qty, "entry_price": entry_fill, "p_win": float(chosen["p_win"]),
                   "exp_ret": float(chosen["exp_ret"])}
        if plan is not None:  # 데이터가 강제 청산 분봉 전에 끝난 경우 (불완전한 날)
            j = rows[-1]
            exit_fill = max(slipped_price(int(f.at[j, "close"]), "sell", costs), lower)
            rt = round_trip(int(pos["entry_price"]), exit_fill, int(pos["qty"]), costs)
            risk.record_exit(from_epoch_ns(int(f.at[j, "end_ts"])), rt.net_pnl)
            pnl_total += rt.net_pnl
            trades.append({**pos, "exit_ts": int(f.at[j, "end_ts"]), "exit_price": exit_fill,
                           "exit_reason": "end_of_data", "gross_pnl": rt.gross_pnl, "cost": rt.total_cost,
                           "net_pnl": rt.net_pnl, "net_ret": rt.net_return,
                           "holding_minutes": int(f.at[j, "bar_idx"]) - plan.entry_bar_idx + 1})

    return BacktestResult(pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(decisions))


def _prev_close_map(daily: pd.DataFrame | None) -> dict[tuple[str, pd.Timestamp], int]:
    """(종목, 거래일) → 전일 종가. 첫날은 없다."""
    if daily is None or daily.empty:
        return {}
    d = daily.assign(day=pd.to_datetime(daily["day"])).sort_values(["symbol", "day"])
    d["prev"] = d.groupby("symbol")["close"].shift(1)
    return {(s, t): int(p) for s, t, p in zip(d["symbol"], d["day"], d["prev"]) if pd.notna(p)}
