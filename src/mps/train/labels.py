"""라벨: 결정 칸마다 "그 다음 칸 시가에 샀다면 청산 규칙으로 언제 얼마에 팔렸을까"와 비용 차감 승패.

- 입력: data.load_bars 결과(종목·날마다 381칸), data.daily_stats 결과, 결정 칸 목록
- 청산 규칙은 common/exits.py ExitPlan 과 같다. 여기서는 하루치를 (결정 칸 × 분봉) 행렬로 한 번에 계산한다
  - tests/test_train_labels.py 가 무작위 경로에서 ExitPlan 을 한 봉씩 돌린 결과와 같은지 대조한다
- 진입: 결정 칸 다음 칸 시가를 호가단위로 올리고 slippage_ticks 틱 더 올린 가격. 상한가 이상이면 살 수 없어 라벨을 만들지 않는다
- 일 ATR(원) = 전일까지 일 ATR 비율 × 전일 종가. 없거나 0 이면 라벨을 만들지 않는다
- 순수익률은 비율 기준 (원 미만 절사는 백테스트가 반영). 승리 = 순수익률 > entry.min_win_return
- 라벨은 정의상 결정 시각 뒤의 분봉을 쓴다. 피처에는 절대 들어가지 않는다 (dataset 단계에서 열을 나눠 둔다)
- DB 테이블은 읽거나 쓰지 않는다
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from mps.common.costs import (
    Costs,
    net_return_rate,
    price_limits,
    round_down_array,
    round_up_array,
    shift_ticks_array,
)
from mps.common.exits import REASON_BREAKEVEN, REASON_FORCE, REASON_STOP, REASON_TRAIL, ExitParams
from mps.train.settings import Strategy

LABEL_COLUMNS: tuple[str, ...] = ("entry_slot", "entry_price", "entry_volume", "exit_slot", "exit_price",
                                  "exit_reason", "net_ret", "label")
_REASONS = np.array([REASON_STOP, REASON_BREAKEVEN, REASON_TRAIL, REASON_FORCE])


def decision_window(slots: list[dt.time], strategy: Strategy) -> tuple[int, int]:
    """결정 칸 범위 (첫 칸, 마지막 칸 포함). 결정 칸 시작 ≥ entry.start, 진입 칸(다음 칸) 시작 ≤ entry.end."""
    first = slots.index(strategy.entry.start)
    last_entry = max(i for i, wall in enumerate(slots) if wall <= strategy.entry.end)
    return first, last_entry - 1


def force_close_slot(slots: list[dt.time], force_close: dt.time) -> int:
    """force_close 시각에 끝나는 칸 (15:15 → 15:14 칸)."""
    minute_before = (dt.datetime.combine(dt.date(2000, 1, 1), force_close) - dt.timedelta(minutes=1)).time()
    return slots.index(minute_before)


def label_decisions(bars: pd.DataFrame, daily: pd.DataFrame, decisions: pd.DataFrame, slots: list[dt.time],
                    strategy: Strategy, costs: Costs) -> pd.DataFrame:
    """결정 칸마다 라벨을 만든다.

    입력: bars (load_bars 출력), daily (daily_stats 출력), decisions (symbol, date, slot — 결정 칸),
          slots (하루 칸 시각), strategy, costs
    출력: symbol, date, slot + LABEL_COLUMNS. 살 수 없거나 ATR 이 없는 결정 칸은 빠진다
    """
    n_slots = len(slots)
    if bars.empty or decisions.empty:
        return pd.DataFrame(columns=["symbol", "date", "slot", *LABEL_COLUMNS])
    n_days = len(bars) // n_slots
    shape = (n_days, n_slots)
    pairs = bars[["symbol", "date"]].iloc[::n_slots].reset_index(drop=True)
    pairs["day_index"] = np.arange(n_days)
    stats = pairs.merge(daily, on=["symbol", "date"], how="left")
    prev_close = bars["prev_close"].to_numpy(np.int64)[::n_slots]
    atr_won = stats["atr_rate"].to_numpy(np.float64) * prev_close
    open_, high, low, close, volume = (bars[c].to_numpy(np.float64).reshape(shape)
                                       for c in ("open", "high", "low", "close", "volume"))
    final = force_close_slot(slots, strategy.exits.force_close)
    jobs = decisions.merge(pairs, on=["symbol", "date"], how="inner").sort_values(["day_index", "slot"])
    outputs: list[pd.DataFrame] = []
    for day_index, group in jobs.groupby("day_index", sort=False):
        atr = atr_won[day_index]
        if not np.isfinite(atr) or atr <= 0 or prev_close[day_index] <= 0:
            continue
        result = label_day(open_[day_index], high[day_index], low[day_index], close[day_index],
                           volume[day_index], group["slot"].to_numpy(np.int64), float(atr),
                           int(prev_close[day_index]), final, strategy.exits, costs, strategy.entry.min_win_return)
        if result.empty:
            continue
        result.insert(0, "symbol", group["symbol"].iloc[0])
        result.insert(1, "date", group["date"].iloc[0])
        outputs.append(result)
    if not outputs:
        return pd.DataFrame(columns=["symbol", "date", "slot", *LABEL_COLUMNS])
    return pd.concat(outputs, ignore_index=True)


def label_day(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, volume: np.ndarray,
              decision_slots: np.ndarray, atr: float, prev_close: int, final: int, params: ExitParams,
              costs: Costs, min_win_return: float) -> pd.DataFrame:
    """한 종목·하루의 결정 칸들 라벨 (행렬 계산). 출력: slot + LABEL_COLUMNS (상한가 진입 불가 칸은 빠짐)."""
    table = costs.tick_size_table
    lower_limit, upper_limit = price_limits(prev_close, costs.price_limit_rate, table)
    entry_slot = decision_slots + 1
    entry_quote = round_up_array(open_[entry_slot], table)
    # 상한가에서 시작하는 칸은 매수 체결을 기대할 수 없다
    buyable = entry_quote < upper_limit
    decision_slots, entry_slot, entry_quote = decision_slots[buyable], entry_slot[buyable], entry_quote[buyable]
    if len(entry_slot) == 0:
        return pd.DataFrame(columns=["slot", *LABEL_COLUMNS])
    entry = shift_ticks_array(entry_quote, costs.slippage_ticks, table).astype(np.float64)
    n = len(entry_slot)
    columns = np.arange(len(open_))[None, :]
    active = (columns >= entry_slot[:, None]) & (columns <= final)

    # 각 봉 직전까지의 고점 (진입가에서 시작): 손절가는 그 봉 전까지 정보로 정한다
    highs = np.where(active, high[None, :], -np.inf)
    peak_through = np.maximum.accumulate(highs, axis=1)
    peak = np.full_like(peak_through, -np.inf)
    peak[:, 1:] = peak_through[:, :-1]
    peak = np.maximum(peak, entry[:, None])

    hard = (entry - params.hard_stop_atr * atr)[:, None] * np.ones_like(peak)
    tightened = peak >= (entry + params.tighten_trigger_atr * atr)[:, None]
    multiple = np.where(tightened, params.tighten_trail_atr, params.trail_atr)
    width = np.minimum(np.maximum(multiple * atr, params.trail_min_pct * peak), params.trail_max_pct * peak)
    trail = peak - width
    breakeven_price = shift_ticks_array(
        round_up_array(entry * (1 + costs.commission_rate) / (1 - costs.commission_rate - costs.sell_tax_rate),
                       table), costs.slippage_ticks, table).astype(np.float64)[:, None]
    breakeven_on = (peak >= (entry + params.breakeven_trigger_atr * atr)[:, None]) & (breakeven_price < peak)
    breakeven = np.where(breakeven_on, breakeven_price, -np.inf)
    stop = np.maximum(np.maximum(hard, breakeven), trail)

    trigger = np.minimum(open_[None, :], stop)
    hit = active & (low[None, :] <= stop) & (trigger > lower_limit)
    any_hit = hit.any(axis=1)
    first_hit = np.where(any_hit, hit.argmax(axis=1), final)
    rows = np.arange(n)
    exit_slot = first_hit
    stop_at = stop[rows, exit_slot]
    # 사유 우선순위: 같은 값이면 stop > breakeven > trail
    reason = np.where(hard[rows, exit_slot] == stop_at, 0,
                      np.where(breakeven[rows, exit_slot] == stop_at, 1, 2))
    reason = np.where(any_hit, reason, 3)
    exit_quote = np.where(any_hit, trigger[rows, exit_slot], close[exit_slot])
    exit_price = shift_ticks_array(round_down_array(exit_quote, table), -costs.slippage_ticks, table)
    net = net_return_rate(entry, exit_price.astype(np.float64), costs)
    return pd.DataFrame({
        "slot": decision_slots, "entry_slot": entry_slot, "entry_price": entry.astype(np.int64),
        "entry_volume": volume[entry_slot].astype(np.int64), "exit_slot": exit_slot.astype(np.int64),
        "exit_price": exit_price.astype(np.int64), "exit_reason": _REASONS[reason], "net_ret": net,
        "label": (net > min_win_return).astype(np.int8),
    })
