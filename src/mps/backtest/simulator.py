"""비용 반영 분봉 백테스트 시뮬레이터 (롱 전용, 청산 조건이 충족될 때까지 여러 날 보유).

흐름 (분봉 j 의 끝 = 결정 시각)
1. 보유 중이면 분봉 j 에서 청산 여부를 본다 (ExitPlan.check_bar). 청산 없으면 손절가를 올린다
   - 새 거래일 첫 분봉 전에 ExitPlan.new_day 로 일 ATR·추세 이탈을 갱신한다 (전일까지의 일봉 값)
   - 강제 청산 시각이 설정돼 있으면(리스크 계층) 그 분봉 종가에 청산한다
2. 보유하지 않았으면 분봉 j 에 결정된 후보 중 하나를 고른다 (choose_candidate). 진입은 days 안에서만 한다
3. RiskManager.check_entry 로 한도를 확인하고, position_size 로 수량을 정한다 (초기 손절가 기준)
4. 분봉 j+1 시가 + 슬리피지로 진입한다
   - 체결 가능성: 수량 ≤ floor(분봉 j+1 거래량 × max_participation_rate). 0 이면 진입하지 않는다
   - 시가가 상한가면 매수 체결 불가로 본다. 일 ATR(전일까지)이 없으면 진입하지 않는다
5. 청산가에도 슬리피지를 반영하고, 손익은 round_trip(원 미만 절사)으로 계산한다
   - 청산 기준가가 하한가 이하이면 매도 체결 불가로 보고 다음 분봉으로 미룬다
   - 청산 수량의 체결 가능성은 따로 제한하지 않는다 (한계: 부분 청산은 모델링하지 않음)
6. days 의 마지막 날 이후에는 새로 진입하지 않고, 보유 포지션이 청산될 때까지(또는 데이터 끝까지) 이어간다
   데이터 끝까지 남은 포지션은 마지막 분봉 종가로 정리한다 (exit_reason end_of_data, 완료되지 않은 거래)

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
from mps.features.labels import entry_cutoff_bar_idx, force_close_bar_idx
from mps.models.decision import choose_candidate

TRADE_COLUMNS: list[str] = ["symbol", "day", "setup", "decision_ts", "entry_ts", "exit_ts", "exit_day", "qty",
                            "entry_price", "exit_price", "exit_reason", "gross_pnl", "cost", "net_pnl", "net_ret",
                            "p_win", "exp_ret", "holding_minutes", "holding_days"]


@dataclass(frozen=True)
class BacktestResult:
    """백테스트 결과.

    trades: TRADE_COLUMNS (day = 진입일, exit_day = 청산일), decisions: 후보별 판정 기록,
    days: 실제로 시뮬레이션한 거래일 (마지막 진입 가능일 이후 보유를 이어간 날 포함),
    unrealized: 보유 상태로 마감한 거래일 → 그날 마지막 분봉 종가 기준 평가손익(원, 비용 전)
    """

    trades: pd.DataFrame
    decisions: pd.DataFrame
    days: list[pd.Timestamp]
    unrealized: pd.Series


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
      features: compute_features 출력 (한 종목, 날짜 순서대로 연속)
      candidates: 이벤트 + 예측 (row, symbol, day, end_ts, setup, p_win, exp_ret)
      daily: 일봉 요약 (가격제한폭 기준용 전일 종가). None 이면 가격제한을 적용하지 않는다
      days: 진입할 수 있는 거래일 (None 이면 candidates 에 있는 모든 날)
    출력: BacktestResult
    """
    f = features.reset_index(drop=True)
    ex = strategy.exits
    risk = RiskManager(limits, calendar, kill_switch_path, min_win_return=strategy.entry.min_win_return)
    cutoff = entry_cutoff_bar_idx(calendar)
    force_idx = force_close_bar_idx(calendar)
    table = costs.tick_size_table
    prev_close = _prev_close_map(daily)
    pnl_total = 0

    cand_by_row = {r: g for r, g in candidates.groupby("row")} if not candidates.empty else {}
    entry_days = sorted(pd.Timestamp(d) for d in (days if days is not None
                                                   else pd.to_datetime(candidates["day"]).unique()))
    day_col = pd.to_datetime(f["day"]).to_numpy()
    all_days = [pd.Timestamp(d) for d in pd.unique(day_col)]
    o_col, h_col, l_col, c_col = (f[k].to_numpy(np.int64) for k in ("open", "high", "low", "close"))
    bar_col, ts_col = f["bar_idx"].to_numpy(np.int64), f["end_ts"].to_numpy(np.int64)
    d_atr, d_ma, d_prev = (f[k].to_numpy(float) for k in ("daily_atr", "daily_ma", "prev_close"))

    trades, decisions, sim_days, unreal = [], [], [], {}
    if not entry_days:
        return BacktestResult(pd.DataFrame(columns=TRADE_COLUMNS), pd.DataFrame(), [], pd.Series(dtype=float))
    entry_set, last_entry_day = set(entry_days), entry_days[-1]
    plan: ExitPlan | None = None
    pos: dict[str, object] = {}

    def close_position(j: int, exit_px: int, reason: str) -> None:
        nonlocal plan, pos, pnl_total
        assert plan is not None
        exit_fill = max(slipped_price(exit_px, "sell", costs), lower)
        rt = round_trip(int(pos["entry_price"]), exit_fill, int(pos["qty"]), costs)
        now = from_epoch_ns(int(ts_col[j]))
        risk.record_exit(now, rt.net_pnl, int(pos["entry_price"]) * int(pos["qty"]))
        pnl_total += rt.net_pnl
        trades.append({**pos, "exit_ts": int(ts_col[j]), "exit_day": pd.Timestamp(day_col[j]), "exit_price": exit_fill,
                       "exit_reason": reason, "gross_pnl": rt.gross_pnl, "cost": rt.total_cost,
                       "net_pnl": rt.net_pnl, "net_ret": rt.net_return})
        plan, pos = None, {}

    for day in all_days:
        if day < entry_days[0]:
            continue
        if day > last_entry_day and plan is None:
            break
        rows = np.flatnonzero(day_col == np.datetime64(day))
        if rows.size == 0:
            continue
        sim_days.append(day)
        symbol = str(f.at[rows[0], "symbol"])
        pc = prev_close.get((symbol, day))
        lower, upper = price_limits(pc, costs.price_limit_rate, table) if pc else (0, 10**12)
        if plan is not None:  # 이월 포지션: 새 거래일 시작 전 갱신
            r0 = int(rows[0])
            plan.new_day(float(d_atr[r0]), float(d_prev[r0]), float(d_ma[r0]), ex, costs)
            pos["holding_days"] = int(pos["holding_days"]) + 1

        for j in rows:
            o, h, lo, c = int(o_col[j]), int(h_col[j]), int(l_col[j]), int(c_col[j])
            b = int(bar_col[j])
            now = from_epoch_ns(int(ts_col[j]))
            forced = force_idx is not None and b >= force_idx

            if plan is not None:
                pos["holding_minutes"] = int(pos["holding_minutes"]) + 1
                hit = plan.check_bar(o, h, lo, c)
                if hit is not None and hit[0] <= lower and not forced:
                    hit = None  # 하한가 매도 체결 불가 → 다음 분봉
                if hit is None and forced:
                    hit = (c, "force_close")
                if hit is not None:
                    close_position(int(j), int(hit[0]), hit[1])
                else:
                    plan.update_after_bar(h, ex, costs)
                    continue  # 보유 중에는 새 진입을 보지 않는다 (동시 보유 1)

            if day not in entry_set:
                continue
            cands = cand_by_row.get(int(j))
            if cands is None:
                continue
            pick = choose_candidate(cands, strategy.entry)
            dec = risk.check_entry(now, symbol, set()) if pick is not None else None
            for idx, cr in cands.iterrows():
                decisions.append({"end_ts": int(ts_col[j]), "setup": cr["setup"], "p_win": cr["p_win"],
                                  "exp_ret": cr["exp_ret"], "picked": idx == pick,
                                  "risk": dec.reason if (dec is not None and idx == pick) else ""})
            if pick is None or dec is None:
                continue
            chosen = cands.loc[pick]
            e = int(j) + 1
            if not dec.allowed or e >= len(f) or day_col[e] != day_col[j] or int(bar_col[e]) > cutoff:
                continue
            atr_d = float(d_atr[j])
            if not (np.isfinite(atr_d) and atr_d > 0):
                continue  # 일 ATR 이 없으면 손절 폭을 정할 수 없다
            e_open = int(o_col[e])
            if e_open >= upper:
                continue  # 상한가 매수 체결 불가
            entry_fill = min(slipped_price(e_open, "buy", costs), upper)
            plan_new = ExitPlan.create(entry_fill, atr_d, ex, costs)
            cash = limits.trading_capital + pnl_total
            qty = risk.position_size(entry_fill, plan_new.stop, float(chosen["p_win"]), cash, costs)
            vol_cap = int(np.floor(int(f.at[e, "volume"]) * costs.max_participation_rate))
            qty = min(qty, vol_cap)
            if qty <= 0:
                continue
            risk.record_entry(now)
            plan = plan_new
            pos = {"symbol": symbol, "day": day, "setup": chosen["setup"], "decision_ts": int(ts_col[j]),
                   "entry_ts": int(ts_col[j]),  # 분봉 j 끝 = 분봉 j+1 시작
                   "qty": qty, "entry_price": entry_fill, "p_win": float(chosen["p_win"]),
                   "exp_ret": float(chosen["exp_ret"]), "holding_minutes": 0, "holding_days": 1}

        if plan is not None:
            last = int(rows[-1])
            unreal[day] = float((int(c_col[last]) - int(pos["entry_price"])) * int(pos["qty"]))

    if plan is not None:  # 데이터 끝까지 청산되지 않은 포지션
        j = len(f) - 1
        close_position(j, int(c_col[j]), "end_of_data")
        unreal.pop(sim_days[-1], None)

    return BacktestResult(pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(decisions), sim_days,
                          pd.Series(unreal, dtype=float))


def _prev_close_map(daily: pd.DataFrame | None) -> dict[tuple[str, pd.Timestamp], int]:
    """(종목, 거래일) → 전일 종가. 첫날은 없다."""
    if daily is None or daily.empty:
        return {}
    d = daily.assign(day=pd.to_datetime(daily["day"])).sort_values(["symbol", "day"])
    d["prev"] = d.groupby("symbol")["close"].shift(1)
    return {(s, t): int(p) for s, t, p in zip(d["symbol"], d["day"], d["prev"]) if pd.notna(p)}
