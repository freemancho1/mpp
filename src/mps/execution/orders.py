"""주문 상태 머신.

상태와 허용 전이
- PENDING_NEW (만들고 아직 접수 전) → ACCEPTED (접수) | REJECTED (거부)
- ACCEPTED → PARTIALLY_FILLED (부분체결) | FILLED (체결) | CANCELED (취소) | REJECTED (접수 후 거부)
- PARTIALLY_FILLED → PARTIALLY_FILLED | FILLED | CANCELED (남은 수량 취소, 체결분은 유지)
- FILLED, CANCELED, REJECTED 는 종료 상태다. 이후 어떤 전이도 허용하지 않는다

허용되지 않은 전이는 OrderStateError 로 막는다. 시각은 모두 aware datetime 이다.
"""

from __future__ import annotations

import datetime as dt
import enum
import itertools
from dataclasses import dataclass, field
from typing import Literal

from mps.common.timeutil import ensure_aware

Side = Literal["buy", "sell"]
OrderType = Literal["market", "limit"]


class OrderStatus(enum.Enum):
    PENDING_NEW = "pending_new"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"


TERMINAL: frozenset[OrderStatus] = frozenset({OrderStatus.FILLED, OrderStatus.CANCELED, OrderStatus.REJECTED})

_ALLOWED: dict[OrderStatus, frozenset[OrderStatus]] = {
    OrderStatus.PENDING_NEW: frozenset({OrderStatus.ACCEPTED, OrderStatus.REJECTED}),
    OrderStatus.ACCEPTED: frozenset({OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED, OrderStatus.CANCELED,
                                     OrderStatus.REJECTED}),
    OrderStatus.PARTIALLY_FILLED: frozenset({OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED,
                                             OrderStatus.CANCELED}),
    OrderStatus.FILLED: frozenset(),
    OrderStatus.CANCELED: frozenset(),
    OrderStatus.REJECTED: frozenset(),
}


class OrderStateError(RuntimeError):
    """허용되지 않은 주문 상태 전이."""


@dataclass(frozen=True)
class Execution:
    """체결 1건. price 원, qty 주, commission·tax 원 (원 미만 절사 후)."""

    ts: dt.datetime
    price: int
    qty: int
    commission: int = 0
    tax: int = 0


# 주문 번호 발급기 (프로세스가 살아 있는 동안 1, 2, 3 …)
_order_counter = itertools.count(1)


def next_order_id(prefix: str = "O") -> str:
    """프로세스 안에서 유일한 주문 ID (예: O00000001)."""
    return f"{prefix}{next(_order_counter):08d}"


@dataclass
class Order:
    """주문 1건. 수량 주, 가격 원."""

    symbol: str
    side: Side
    qty: int
    order_type: OrderType
    created_at: dt.datetime
    limit_price: int | None = None
    order_id: str = field(default_factory=next_order_id)
    tag: str = ""                      # 진입·청산 사유 등 (원장 기록용)
    status: OrderStatus = OrderStatus.PENDING_NEW
    filled_qty: int = 0
    executions: list[Execution] = field(default_factory=list)
    reject_reason: str = ""
    updated_at: dt.datetime | None = None

    def __post_init__(self) -> None:
        ensure_aware(self.created_at)
        if self.qty <= 0:
            raise ValueError(f"주문 수량은 양수여야 합니다: {self.qty}")
        if self.order_type == "limit" and (self.limit_price is None or self.limit_price <= 0):
            raise ValueError("지정가 주문에는 양수 지정가가 필요합니다")
        if self.order_type == "market" and self.limit_price is not None:
            raise ValueError("시장가 주문에는 지정가를 쓰지 않습니다")
        self.updated_at = self.created_at

    # ----- 조회 -----

    @property
    def remaining(self) -> int:
        return self.qty - self.filled_qty

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL

    @property
    def avg_price(self) -> float:
        """평균 체결가 (원). 체결이 없으면 0."""
        if not self.filled_qty:
            return 0.0
        # 체결 금액 합 ÷ 체결 수량 (수량 가중 평균)
        return sum(execution.price * execution.qty for execution in self.executions) / self.filled_qty

    # ----- 전이 -----

    def _transition(self, to: OrderStatus, when: dt.datetime) -> None:
        """상태를 to 로 바꾼다. 허용 표(_ALLOWED)에 없는 전이는 OrderStateError (조용히 넘어가지 않는다)."""
        ensure_aware(when)
        if to not in _ALLOWED[self.status]:
            raise OrderStateError(f"{self.order_id}: {self.status.value} → {to.value} 전이는 허용되지 않습니다")
        self.status = to
        self.updated_at = when

    def accept(self, when: dt.datetime) -> None:
        """접수."""
        self._transition(OrderStatus.ACCEPTED, when)

    def reject(self, reason: str, when: dt.datetime) -> None:
        """거부 (접수 전 또는 접수 후)."""
        self._transition(OrderStatus.REJECTED, when)
        self.reject_reason = reason

    def fill(self, execution: Execution) -> None:
        """체결 반영. 남은 수량을 넘으면 OrderStateError."""
        if execution.qty <= 0:
            raise ValueError("체결 수량은 양수여야 합니다")
        if self.status not in (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED):
            raise OrderStateError(f"{self.order_id}: {self.status.value} 상태에서는 체결될 수 없습니다")
        if execution.qty > self.remaining:
            raise OrderStateError(f"{self.order_id}: 체결 수량 {execution.qty} 이 남은 수량 {self.remaining} 을 넘습니다")
        # 남은 수량을 다 채우면 체결 완료, 아니면 부분체결
        to = OrderStatus.FILLED if execution.qty == self.remaining else OrderStatus.PARTIALLY_FILLED
        self._transition(to, execution.ts)
        self.executions.append(execution)
        self.filled_qty += execution.qty

    def cancel(self, when: dt.datetime) -> None:
        """남은 수량 취소. 체결된 수량은 그대로 남는다."""
        self._transition(OrderStatus.CANCELED, when)
