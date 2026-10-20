"""브로커 인터페이스.

엔진은 이 인터페이스로만 주문한다. 모의 브로커(SimBroker)와, 나중에 붙일 KIS 브로커가 같은 인터페이스를 구현한다.
"""

from __future__ import annotations

import abc
import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass

from mps.execution.orders import Execution, Order

FillCallback = Callable[[Order, Execution], None]


@dataclass
class Position:
    """보유 포지션 (롱). qty 주, cost 는 남은 수량의 매수 원가(체결금액 + 매수 수수료, 원), realized 는 누적 실현손익(원)."""

    symbol: str
    qty: int = 0
    cost: int = 0
    realized: int = 0

    @property
    def avg_cost(self) -> float:
        """주당 평균 원가 (원, 수수료 포함)."""
        return self.cost / self.qty if self.qty else 0.0


class Broker(abc.ABC):
    """비동기 브로커 인터페이스."""

    @abc.abstractmethod
    async def submit(self, order: Order, now: dt.datetime) -> Order:
        """주문을 보낸다. 반환된 Order 의 상태는 ACCEPTED 또는 REJECTED 다."""

    @abc.abstractmethod
    async def cancel(self, order_id: str, now: dt.datetime) -> Order:
        """미체결 수량을 취소한다."""

    @abc.abstractmethod
    async def get_order(self, order_id: str) -> Order:
        """주문 조회."""

    @abc.abstractmethod
    async def positions(self) -> dict[str, Position]:
        """보유 포지션 (수량 0 인 종목은 뺀다)."""

    @abc.abstractmethod
    async def cash(self) -> int:
        """주문 가능 현금 (원)."""

    @abc.abstractmethod
    def on_fill(self, callback: FillCallback) -> None:
        """체결 알림 콜백을 등록한다."""

    @abc.abstractmethod
    def off_fill(self, callback: FillCallback) -> None:
        """등록한 체결 알림 콜백을 해제한다 (하루 단위 엔진이 끝날 때)."""
