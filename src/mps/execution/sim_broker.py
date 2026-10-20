"""모의 브로커: 실시간(또는 리플레이) 체결 틱에 맞춰 주문을 체결한다. 외부와 통신하지 않는다.

체결 규칙
- 시장가 매수: 체결 틱 가격 + 슬리피지 틱 (상한가를 넘지 않음). 시장가 매도: − 슬리피지 틱 (하한가 아래로 안 감)
- 지정가 매수: 틱 가격 ≤ 지정가일 때 틱 가격으로. 지정가 매도: 틱 가격 ≥ 지정가일 때 틱 가격으로
- 상한가에 닿은 틱에서는 매수가, 하한가에 닿은 틱에서는 매도가 체결되지 않는다 (체결 불가 가정)
- 한 틱에서 가져갈 수 있는 수량 = max(1, floor(틱 수량 × max_participation_rate)). 넘는 수량은 부분체결로 남는다
- 단일가 체결(side 0, 시가·종가 동시호가): 미체결 시장가 주문만 그 단일가로 체결한다 (슬리피지 없음, 같은 수량 상한)
  - 장 마감 강제 청산이 접속매매 중 다 체결되지 않았을 때 남은 수량이 종가 단일가에서 체결되는 경로다
  - 지정가 주문의 동시호가 참여는 모델링하지 않는다
- 수수료·거래세는 mps.common.costs 규칙(원 미만 절사)으로 현금에 반영한다

주문 검증 (접수 거부 사유)
- 지정가가 호가단위에 맞지 않거나 가격제한폭 밖
- 매도 수량이 보유(미체결 매도 포함) 수량을 넘음 (공매도 금지)
- 매수 예상 금액이 주문 가능 현금(미체결 매수 예약 포함)을 넘음
"""

from __future__ import annotations

import datetime as dt
import math

from mps.common.config import Costs
from mps.common.costs import fill_cost, slipped_price
from mps.common.ticks import is_valid_price, price_limits, shift_ticks
from mps.execution.broker import Broker, FillCallback, Position
from mps.execution.orders import Execution, Order, OrderStatus


class SimBroker(Broker):
    """모의 브로커. 입력: costs, cash (시작 현금, 원)."""

    def __init__(self, costs: Costs, cash: int) -> None:
        self.costs = costs
        self._cash = int(cash)
        self._orders: dict[str, Order] = {}
        self._open: list[str] = []
        self._positions: dict[str, Position] = {}
        self._limits: dict[str, tuple[int, int]] = {}
        self._last_price: dict[str, int] = {}
        self._callbacks: list[FillCallback] = []

    # ----- 기준가 -----

    def set_reference(self, symbol: str, prev_close: int) -> None:
        """당일 가격제한폭 기준(전일 종가, 원)을 정한다. 장 시작 전에 부른다."""
        self._limits[symbol] = price_limits(prev_close, self.costs.price_limit_rate, self.costs.tick_size_table)
        self._last_price.setdefault(symbol, prev_close)

    def limits(self, symbol: str) -> tuple[int, int]:
        """(하한가, 상한가). set_reference 를 부르지 않았으면 KeyError."""
        return self._limits[symbol]

    # ----- Broker 인터페이스 -----

    def on_fill(self, callback: FillCallback) -> None:
        self._callbacks.append(callback)

    def off_fill(self, callback: FillCallback) -> None:
        self._callbacks = [c for c in self._callbacks if c != callback]

    async def submit(self, order: Order, now: dt.datetime) -> Order:
        self._orders[order.order_id] = order
        reason = self._validate(order)
        if reason:
            order.reject(reason, now)
        else:
            order.accept(now)
            self._open.append(order.order_id)
        return order

    async def cancel(self, order_id: str, now: dt.datetime) -> Order:
        order = self._orders[order_id]
        order.cancel(now)
        if order_id in self._open:
            self._open.remove(order_id)
        return order

    async def get_order(self, order_id: str) -> Order:
        return self._orders[order_id]

    async def positions(self) -> dict[str, Position]:
        return {s: p for s, p in self._positions.items() if p.qty > 0}

    async def cash(self) -> int:
        return self._cash

    # ----- 동기 조회 (엔진·테스트용) -----

    def position(self, symbol: str) -> Position:
        return self._positions.setdefault(symbol, Position(symbol))

    @property
    def cash_now(self) -> int:
        return self._cash

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        return [self._orders[i] for i in self._open if symbol is None or self._orders[i].symbol == symbol]

    # ----- 검증 -----

    def _reserved_cash(self) -> int:
        total = 0
        for o in self.open_orders():
            if o.side == "buy":
                total += self._buy_estimate(o.symbol, o.remaining, o.limit_price)
        return total

    def _buy_estimate(self, symbol: str, qty: int, limit_price: int | None) -> int:
        if limit_price is not None:
            px = limit_price
        else:
            last = self._last_price.get(symbol)
            if last is None:
                return 0
            px = shift_ticks(last, self.costs.slippage_ticks + 1, self.costs.tick_size_table)
            if symbol in self._limits:
                px = min(px, self._limits[symbol][1])
        notional = px * qty
        return notional + math.floor(notional * self.costs.commission_rate)

    def _validate(self, order: Order) -> str:
        table = self.costs.tick_size_table
        if order.symbol not in self._limits:
            return "no_reference_price"
        lower, upper = self._limits[order.symbol]
        if order.limit_price is not None:
            if not is_valid_price(order.limit_price, table):
                return "invalid_tick"
            if not lower <= order.limit_price <= upper:
                return "outside_price_limit"
        if order.side == "sell":
            pending = sum(o.remaining for o in self.open_orders(order.symbol) if o.side == "sell")
            if order.qty + pending > self.position(order.symbol).qty:
                return "insufficient_position"
        else:
            need = self._buy_estimate(order.symbol, order.qty, order.limit_price)
            if need + self._reserved_cash() > self._cash:
                return "insufficient_cash"
        return ""

    # ----- 체결 -----

    def on_trade(self, symbol: str, ts: dt.datetime, price: int, qty: int, side: int) -> list[Execution]:
        """시장 체결 틱 1건을 받아 미체결 주문을 체결한다. 반환: 이번에 생긴 체결 목록."""
        self._last_price[symbol] = price
        if symbol not in self._limits:
            return []
        auction = side == 0
        lower, upper = self._limits[symbol]
        capacity = max(1, math.floor(qty * self.costs.max_participation_rate))
        done: list[Execution] = []
        for oid in list(self._open):
            order = self._orders[oid]
            if order.symbol != symbol or capacity <= 0:
                continue
            if auction and order.order_type != "market":
                continue
            fill_px = self._fill_price(order, price, lower, upper, auction)
            if fill_px is None:
                continue
            q = min(order.remaining, capacity)
            if order.side == "buy":
                # 체결 직전 현금 재확인 (부족하면 가능한 만큼만)
                affordable = math.floor(self._cash / (fill_px * (1 + self.costs.commission_rate)))
                q = min(q, affordable)
                if q <= 0:
                    continue
            f = fill_cost(order.side, fill_px, q, self.costs)
            exe = Execution(ts=ts, price=fill_px, qty=q, commission=f.commission, tax=f.tax)
            order.fill(exe)
            self._apply(order, f.cash_flow, q)
            capacity -= q
            if order.status == OrderStatus.FILLED:
                self._open.remove(oid)
            done.append(exe)
            for cb in self._callbacks:
                cb(order, exe)
        return done

    def _fill_price(self, order: Order, price: int, lower: int, upper: int, auction: bool = False) -> int | None:
        if order.side == "buy":
            if price >= upper:
                return None
            if auction:
                return price
            if order.order_type == "market":
                return min(slipped_price(price, "buy", self.costs), upper)
            return price if price <= (order.limit_price or 0) else None
        if price <= lower:
            return None
        if auction:
            return price
        if order.order_type == "market":
            return max(slipped_price(price, "sell", self.costs), lower)
        return price if price >= (order.limit_price or 0) else None

    def _apply(self, order: Order, cash_flow: int, qty: int) -> None:
        self._cash += cash_flow
        pos = self.position(order.symbol)
        if order.side == "buy":
            pos.qty += qty
            pos.cost += -cash_flow
        else:
            part = pos.cost if qty == pos.qty else round(pos.cost * qty / pos.qty)
            pos.cost -= part
            pos.qty -= qty
            pos.realized += cash_flow - part
