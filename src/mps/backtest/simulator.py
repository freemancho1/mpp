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
    rows = features.reset_index(drop=True)
    exit_params = strategy.exits
    # 리스크 판정·기록은 실시간 엔진과 같은 RiskManager 를 쓴다
    risk = RiskManager(limits, calendar, kill_switch_path, min_win_return=strategy.entry.min_win_return)
    cutoff_idx = entry_cutoff_bar_idx(calendar)
    force_idx = force_close_bar_idx(calendar)
    table = costs.tick_size_table
    prev_close_by_day = _prev_close_map(daily)
    pnl_total = 0   # 지금까지 실현 손익 합 (원). 운용 가능 현금 = 운용자금 + 이 값

    # 분봉 행 번호 → 그 분봉에 결정된 후보들
    candidates_by_row = {row: group for row, group in candidates.groupby("row")} if not candidates.empty else {}
    entry_days = sorted(pd.Timestamp(day) for day in (days if days is not None
                                                       else pd.to_datetime(candidates["day"]).unique()))
    # 반복 안에서 빠르게 읽으려고 열을 numpy 배열로 꺼내 둔다
    day_column = pd.to_datetime(rows["day"]).to_numpy()
    all_days = [pd.Timestamp(day) for day in pd.unique(day_column)]
    open_column, high_column, low_column, close_column = (rows[name].to_numpy(np.int64)
                                                          for name in ("open", "high", "low", "close"))
    bar_column, end_ts_column = rows["bar_idx"].to_numpy(np.int64), rows["end_ts"].to_numpy(np.int64)
    daily_atr_column, daily_ma_column, prev_close_column = (rows[name].to_numpy(float)
                                                            for name in ("daily_atr", "daily_ma", "prev_close"))

    trades, decisions, simulated_days, unrealized = [], [], [], {}
    if not entry_days:
        return BacktestResult(pd.DataFrame(columns=TRADE_COLUMNS), pd.DataFrame(), [], pd.Series(dtype=float))
    entry_day_set, last_entry_day = set(entry_days), entry_days[-1]
    plan: ExitPlan | None = None          # 보유 중이면 청산 계획
    position: dict[str, object] = {}      # 보유 중인 거래 정보 (청산 때 trades 한 줄이 된다)
    lower_limit, upper_limit = 0, 10**12  # 그날 가격제한폭 (날마다 바뀐다)

    def close_position(row_number: int, exit_price: int, reason: str) -> None:
        """청산: 매도 슬리피지 반영(하한가 아래로는 안 감) → 왕복 손익 → 리스크 기록 → 거래 한 줄."""
        nonlocal plan, position, pnl_total
        assert plan is not None
        exit_fill = max(slipped_price(exit_price, "sell", costs), lower_limit)
        trip = round_trip(int(position["entry_price"]), exit_fill, int(position["qty"]), costs)
        now = from_epoch_ns(int(end_ts_column[row_number]))
        risk.record_exit(now, trip.net_pnl, int(position["entry_price"]) * int(position["qty"]))
        pnl_total += trip.net_pnl
        trades.append({**position, "exit_ts": int(end_ts_column[row_number]),
                       "exit_day": pd.Timestamp(day_column[row_number]), "exit_price": exit_fill,
                       "exit_reason": reason, "gross_pnl": trip.gross_pnl, "cost": trip.total_cost,
                       "net_pnl": trip.net_pnl, "net_ret": trip.net_return})
        plan, position = None, {}

    for day in all_days:
        if day < entry_days[0]:
            continue
        # 마지막 진입 가능일이 지났고 보유도 없으면 끝
        if day > last_entry_day and plan is None:
            break
        day_rows = np.flatnonzero(day_column == np.datetime64(day))
        if day_rows.size == 0:
            continue
        simulated_days.append(day)
        symbol = str(rows.at[day_rows[0], "symbol"])
        # 그날 가격제한폭 (전일 종가를 모르면 제한 없음)
        prev_close = prev_close_by_day.get((symbol, day))
        lower_limit, upper_limit = (price_limits(prev_close, costs.price_limit_rate, table) if prev_close
                                    else (0, 10**12))
        if plan is not None:  # 이월 포지션: 새 거래일 시작 전 갱신
            first_row = int(day_rows[0])
            plan.new_day(float(daily_atr_column[first_row]), float(prev_close_column[first_row]),
                         float(daily_ma_column[first_row]), exit_params, costs)
            position["holding_days"] = int(position["holding_days"]) + 1

        for row_number in day_rows:
            open_price, high_price = int(open_column[row_number]), int(high_column[row_number])
            low_price, close_price = int(low_column[row_number]), int(close_column[row_number])
            bar_number = int(bar_column[row_number])
            now = from_epoch_ns(int(end_ts_column[row_number]))
            forced = force_idx is not None and bar_number >= force_idx   # 강제 청산 시각 이후 분봉

            # 1) 보유 중: 이 분봉에서 청산되는지
            if plan is not None:
                position["holding_minutes"] = int(position["holding_minutes"]) + 1
                hit = plan.check_bar(open_price, high_price, low_price, close_price)
                if hit is not None and hit[0] <= lower_limit and not forced:
                    hit = None  # 하한가 매도 체결 불가 → 다음 분봉
                if hit is None and forced:
                    hit = (close_price, "force_close")
                if hit is not None:
                    close_position(int(row_number), int(hit[0]), hit[1])
                else:
                    plan.update_after_bar(high_price, exit_params, costs)
                    continue  # 보유 중에는 새 진입을 보지 않는다 (동시 보유 1)

            # 2) 보유가 없으면: 이 분봉에 결정된 후보 중 하나를 고른다
            if day not in entry_day_set:
                continue
            row_candidates = candidates_by_row.get(int(row_number))
            if row_candidates is None:
                continue
            picked = choose_candidate(row_candidates, strategy.entry)
            decision = risk.check_entry(now, symbol, set()) if picked is not None else None
            for candidate_index, candidate in row_candidates.iterrows():
                decisions.append({"end_ts": int(end_ts_column[row_number]), "setup": candidate["setup"],
                                  "p_win": candidate["p_win"], "exp_ret": candidate["exp_ret"],
                                  "picked": candidate_index == picked,
                                  "risk": decision.reason if (decision is not None and candidate_index == picked)
                                  else ""})
            if picked is None or decision is None:
                continue
            chosen = row_candidates.loc[picked]
            # 3) 진입은 다음 분봉(같은 날, 진입 마감 이전) 시가
            entry_row = int(row_number) + 1
            if (not decision.allowed or entry_row >= len(rows) or day_column[entry_row] != day_column[row_number]
                    or int(bar_column[entry_row]) > cutoff_idx):
                continue
            daily_atr = float(daily_atr_column[row_number])
            if not (np.isfinite(daily_atr) and daily_atr > 0):
                continue  # 일 ATR 이 없으면 손절 폭을 정할 수 없다
            entry_open = int(open_column[entry_row])
            if entry_open >= upper_limit:
                continue  # 상한가 매수 체결 불가
            entry_fill = min(slipped_price(entry_open, "buy", costs), upper_limit)
            new_plan = ExitPlan.create(entry_fill, daily_atr, exit_params, costs)
            # 4) 수량: 리스크 규칙(손절 폭 기준) → 그 분봉 거래량 × 참여율 상한으로 다시 자른다
            cash = limits.trading_capital + pnl_total
            qty = risk.position_size(entry_fill, new_plan.stop, float(chosen["p_win"]), cash, costs)
            volume_cap = int(np.floor(int(rows.at[entry_row, "volume"]) * costs.max_participation_rate))
            qty = min(qty, volume_cap)
            if qty <= 0:
                continue
            risk.record_entry(now)
            plan = new_plan
            position = {"symbol": symbol, "day": day, "setup": chosen["setup"],
                        "decision_ts": int(end_ts_column[row_number]),
                        "entry_ts": int(end_ts_column[row_number]),  # 분봉 j 끝 = 분봉 j+1 시작
                        "qty": qty, "entry_price": entry_fill, "p_win": float(chosen["p_win"]),
                        "exp_ret": float(chosen["exp_ret"]), "holding_minutes": 0, "holding_days": 1}

        # 보유한 채 하루가 끝나면 그날 평가손익을 기록한다 (최대 낙폭 계산용)
        if plan is not None:
            last_row = int(day_rows[-1])
            unrealized[day] = float((int(close_column[last_row]) - int(position["entry_price"])) * int(position["qty"]))

    if plan is not None:  # 데이터 끝까지 청산되지 않은 포지션
        last_row = len(rows) - 1
        close_position(last_row, int(close_column[last_row]), "end_of_data")
        unrealized.pop(simulated_days[-1], None)

    return BacktestResult(pd.DataFrame(trades, columns=TRADE_COLUMNS), pd.DataFrame(decisions), simulated_days,
                          pd.Series(unrealized, dtype=float))


def _prev_close_map(daily: pd.DataFrame | None) -> dict[tuple[str, pd.Timestamp], int]:
    """(종목, 거래일) → 전일 종가. 첫날은 없다."""
    if daily is None or daily.empty:
        return {}
    ordered = daily.assign(day=pd.to_datetime(daily["day"])).sort_values(["symbol", "day"])
    ordered["prev"] = ordered.groupby("symbol")["close"].shift(1)
    return {(symbol, day): int(prev) for symbol, day, prev in zip(ordered["symbol"], ordered["day"], ordered["prev"])
            if pd.notna(prev)}
