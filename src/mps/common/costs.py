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

# 체결 방향 (롱 전용 시스템이라 매수 = 진입, 매도 = 청산)
Side = Literal["buy", "sell"]

# 부동소수 오차 정리 자릿수 (1e-6원)
_WON_DECIMALS = 6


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
    # 예: 0.015% × 1,000,000 = 149.99999999 가 되면 149 로 잘못 내려가므로 먼저 정리한다
    return int(math.floor(round(value, _WON_DECIMALS)))


def slipped_price(price: int, side: Side, costs: Costs) -> int:
    """슬리피지를 반영한 체결가. 매수는 위로, 매도는 아래로 slippage_ticks 틱 이동한다."""
    # 매수는 더 비싸게, 매도는 더 싸게 체결된다고 본다 (항상 불리한 방향)
    tick_shift = costs.slippage_ticks if side == "buy" else -costs.slippage_ticks
    return shift_ticks(price, tick_shift, costs.tick_size_table)


def fill_cost(side: Side, price: int, qty: int, costs: Costs) -> Fill:
    """체결가 price, 수량 qty 한쪽 체결의 비용 내역 (슬리피지는 이미 price 에 반영됐다고 본다)."""
    if qty <= 0:
        raise ValueError(f"수량은 양수여야 합니다: {qty}")
    # 체결 금액 (원)
    notional = price * qty
    # 수수료는 매수·매도 모두, 원 미만 절사
    commission = _floor_won(notional * costs.commission_rate)
    # 거래세는 매도에만 붙는다
    tax = _floor_won(notional * costs.sell_tax_rate) if side == "sell" else 0
    if side == "buy":
        # 매수: 체결 금액 + 수수료가 계좌에서 나간다
        cash_flow = -(notional + commission)
    else:
        # 매도: 체결 금액에서 수수료·거래세를 뺀 만큼 들어온다
        cash_flow = notional - commission - tax
    return Fill(side, price, qty, notional, commission, tax, cash_flow)


def round_trip(entry_price: int, exit_price: int, qty: int, costs: Costs) -> RoundTrip:
    """롱 포지션 왕복 손익. entry_price·exit_price 는 실제 체결가(슬리피지 반영 후)."""
    entry_fill = fill_cost("buy", entry_price, qty, costs)
    exit_fill = fill_cost("sell", exit_price, qty, costs)
    # 비용 전 손익 = 가격 차이 × 수량
    gross_pnl = (exit_price - entry_price) * qty
    # 비용 = 매수 수수료 + 매도 수수료 + 매도 거래세 (슬리피지는 이미 체결가에 들어 있다)
    total_cost = entry_fill.commission + exit_fill.commission + exit_fill.tax
    net_pnl = gross_pnl - total_cost
    # 수익률의 분모는 진입 체결 금액 (수수료 제외)
    return RoundTrip(entry_fill, exit_fill, gross_pnl, total_cost, net_pnl, net_pnl / entry_fill.notional)


def round_trip_cost_rate(price: int, costs: Costs) -> float:
    """가격 price 근처에서 왕복 비용의 근사 비율 (수수료 2회 + 거래세 + 슬리피지 왕복).

    라벨·진입 기준 계산용 근사치다. 실제 손익은 round_trip 으로 계산한다.
    """
    # 같은 가격에서 바로 사고팔 때 슬리피지로 잃는 폭 (매수 체결가 − 매도 체결가)
    buy_fill_price = slipped_price(price, "buy", costs)
    sell_fill_price = slipped_price(price, "sell", costs)
    slippage_rate = (buy_fill_price - sell_fill_price) / price
    # 수수료 2번(매수·매도) + 거래세 1번(매도) + 슬리피지 왕복
    return 2 * costs.commission_rate + costs.sell_tax_rate + slippage_rate
