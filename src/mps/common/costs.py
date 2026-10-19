"""거래비용 계산 (수수료·거래세·슬리피지).

- 가격은 원 단위 정수, 수량은 주 단위 정수
- 수수료·거래세는 원 미만 절사(floor)한다. 국내 증권사·거래세 관행에 맞춘 규칙이며,
  실계좌 연결 후 체결 내역과 대조해서 확인한다
- 슬리피지는 체결가를 불리한 방향으로 slippage_ticks 틱 옮겨서 반영한다
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from mps.common.config import Costs
from mps.common.ticks import shift_ticks

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Fill:
    """한쪽 체결의 금액 내역. 단위: 원."""

    side: Side
    price: int
    qty: int
    notional: int     # price × qty
    commission: int
    tax: int          # 매도만 발생
    cash_flow: int    # 계좌 현금 변화 (매수 음수, 매도 양수)


@dataclass(frozen=True)
class RoundTrip:
    """매수→매도 왕복 손익. 단위: 원, 비율은 진입 금액 대비 소수."""

    entry: Fill
    exit: Fill
    gross_pnl: int    # (청산가 − 진입가) × 수량
    total_cost: int   # 수수료 + 거래세
    net_pnl: int      # gross_pnl − total_cost
    net_return: float  # net_pnl / 진입 금액


def _floor_won(value: float) -> int:
    """원 미만 절사. 부동소수 오차를 1e-6원 단위에서 정리한 뒤 내린다."""
    return int(math.floor(round(value, 6)))


def slipped_price(price: int, side: Side, costs: Costs) -> int:
    """슬리피지를 반영한 체결가. 매수는 위로, 매도는 아래로 slippage_ticks 틱 이동한다."""
    n = costs.slippage_ticks if side == "buy" else -costs.slippage_ticks
    return shift_ticks(price, n, costs.tick_size_table)


def fill_cost(side: Side, price: int, qty: int, costs: Costs) -> Fill:
    """체결가 price, 수량 qty 한쪽 체결의 비용 내역 (슬리피지는 이미 price 에 반영됐다고 본다)."""
    if qty <= 0:
        raise ValueError(f"수량은 양수여야 합니다: {qty}")
    notional = price * qty
    commission = _floor_won(notional * costs.commission_rate)
    tax = _floor_won(notional * costs.sell_tax_rate) if side == "sell" else 0
    if side == "buy":
        cash = -(notional + commission)
    else:
        cash = notional - commission - tax
    return Fill(side, price, qty, notional, commission, tax, cash)


def round_trip(entry_price: int, exit_price: int, qty: int, costs: Costs) -> RoundTrip:
    """롱 포지션 왕복 손익. entry_price·exit_price 는 실제 체결가(슬리피지 반영 후)."""
    entry = fill_cost("buy", entry_price, qty, costs)
    exit_ = fill_cost("sell", exit_price, qty, costs)
    gross = (exit_price - entry_price) * qty
    total_cost = entry.commission + exit_.commission + exit_.tax
    net = gross - total_cost
    return RoundTrip(entry, exit_, gross, total_cost, net, net / entry.notional)


def round_trip_cost_rate(price: int, costs: Costs) -> float:
    """가격 price 근처에서 왕복 비용의 근사 비율 (수수료 2회 + 거래세 + 슬리피지 왕복).

    라벨·진입 기준 계산용 근사치다. 실제 손익은 round_trip 으로 계산한다.
    """
    entry = slipped_price(price, "buy", costs)
    exit_ = slipped_price(price, "sell", costs)
    slip = (entry - exit_) / price
    return 2 * costs.commission_rate + costs.sell_tax_rate + slip
