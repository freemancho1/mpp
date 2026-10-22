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
        self._cash = int(cash)                              # 현금 (원)
        self._orders: dict[str, Order] = {}                 # 주문 ID → 주문 (모든 주문)
        self._open: list[str] = []                          # 미체결 주문 ID (접수 순서 = 체결 우선순위)
        self._positions: dict[str, Position] = {}           # 종목 → 포지션
        self._limits: dict[str, tuple[int, int]] = {}       # 종목 → (하한가, 상한가)
        self._last_price: dict[str, int] = {}               # 종목 → 마지막 체결가 (시장가 매수 예상 금액용)
        self._callbacks: list[FillCallback] = []            # 체결 알림 받을 함수들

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
        self._callbacks = [registered for registered in self._callbacks if registered != callback]

    async def submit(self, order: Order, now: dt.datetime) -> Order:
        """검증을 통과하면 접수(ACCEPTED), 아니면 거부(REJECTED). 체결은 이후 on_market_trade 에서."""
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
        return {symbol: position for symbol, position in self._positions.items() if position.qty > 0}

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
        """미체결 매수 주문이 묶어 두는 예상 금액 합 (원). 같은 현금을 두 번 쓰지 않게 한다."""
        total = 0
        for order in self.open_orders():
            if order.side == "buy":
                total += self._buy_estimate(order.symbol, order.remaining, order.limit_price)
        return total

    def _buy_estimate(self, symbol: str, qty: int, limit_price: int | None) -> int:
        """매수 예상 금액 (원, 수수료 포함). 지정가면 지정가, 시장가면 마지막 가격 + 슬리피지 + 1틱 (보수적)."""
        if limit_price is not None:
            estimate_price = limit_price
        else:
            last_price = self._last_price.get(symbol)
            if last_price is None:
                return 0
            estimate_price = shift_ticks(last_price, self.costs.slippage_ticks + 1, self.costs.tick_size_table)
            # 상한가보다 비싸게는 체결되지 않는다
            if symbol in self._limits:
                estimate_price = min(estimate_price, self._limits[symbol][1])
        notional = estimate_price * qty
        return notional + math.floor(notional * self.costs.commission_rate)

    def _validate(self, order: Order) -> str:
        """접수 전 검증. 거부 사유 코드 또는 "" (통과)."""
        table = self.costs.tick_size_table
        # 기준가(전일 종가)가 없으면 가격제한폭을 몰라 받지 않는다
        if order.symbol not in self._limits:
            return "no_reference_price"
        lower_limit, upper_limit = self._limits[order.symbol]
        if order.limit_price is not None:
            if not is_valid_price(order.limit_price, table):
                return "invalid_tick"
            if not lower_limit <= order.limit_price <= upper_limit:
                return "outside_price_limit"
        if order.side == "sell":
            # 공매도 금지: 보유 수량 − 이미 걸어 둔 매도 수량보다 많이 팔 수 없다
            pending_sell = sum(open_order.remaining for open_order in self.open_orders(order.symbol)
                               if open_order.side == "sell")
            if order.qty + pending_sell > self.position(order.symbol).qty:
                return "insufficient_position"
        else:
            # 매수: 예상 금액 + 다른 미체결 매수 예약 ≤ 현금
            need = self._buy_estimate(order.symbol, order.qty, order.limit_price)
            if need + self._reserved_cash() > self._cash:
                return "insufficient_cash"
        return ""

    # ----- 체결 -----

    def on_market_trade(self, symbol: str, ts: dt.datetime, price: int, qty: int, side: int) -> list[Execution]:
        """시장 체결 틱 1건을 받아 미체결 주문을 체결한다. 반환: 이번에 생긴 체결 목록.

        입력: symbol, ts (aware), price (원), qty (그 틱 체결량, 주), side (+1 매수 주도, −1 매도 주도, 0 단일가)
        """
        self._last_price[symbol] = price
        if symbol not in self._limits:
            return []
        is_auction = side == 0
        lower_limit, upper_limit = self._limits[symbol]
        # 한 틱에서 우리 주문이 가져갈 수 있는 수량 = 그 틱 체결량 × 참여율 상한 (최소 1주)
        capacity = max(1, math.floor(qty * self.costs.max_participation_rate))
        executions: list[Execution] = []
        for order_id in list(self._open):
            order = self._orders[order_id]
            if order.symbol != symbol or capacity <= 0:
                continue
            # 단일가 체결에는 시장가 주문만 참여한다 (지정가 동시호가는 모델링하지 않음)
            if is_auction and order.order_type != "market":
                continue
            fill_price = self._fill_price(order, price, lower_limit, upper_limit, is_auction)
            if fill_price is None:
                continue
            fill_qty = min(order.remaining, capacity)
            if order.side == "buy":
                # 체결 직전 현금 재확인 (부족하면 가능한 만큼만)
                affordable = math.floor(self._cash / (fill_price * (1 + self.costs.commission_rate)))
                fill_qty = min(fill_qty, affordable)
                if fill_qty <= 0:
                    continue
            # 수수료·세금은 공통 비용 규칙으로 계산한다 (백테스트·원장과 같은 값)
            fill = fill_cost(order.side, fill_price, fill_qty, self.costs)
            execution = Execution(ts=ts, price=fill_price, qty=fill_qty, commission=fill.commission, tax=fill.tax)
            order.fill(execution)
            self._apply(order, fill.cash_flow, fill_qty)
            capacity -= fill_qty
            if order.status == OrderStatus.FILLED:
                self._open.remove(order_id)
            executions.append(execution)
            for callback in self._callbacks:
                callback(order, execution)
        return executions

    def _fill_price(self, order: Order, price: int, lower_limit: int, upper_limit: int,
                    is_auction: bool = False) -> int | None:
        """이 틱에서 이 주문이 체결될 가격. 체결되지 않으면 None."""
        if order.side == "buy":
            # 상한가 틱에서는 매수가 체결되지 않는다고 본다 (매도 잔량이 없어 줄을 서야 하므로)
            if price >= upper_limit:
                return None
            if is_auction:
                return price
            # 시장가 매수: 틱 가격 + 슬리피지 (상한가를 넘지 않음)
            if order.order_type == "market":
                return min(slipped_price(price, "buy", self.costs), upper_limit)
            # 지정가 매수: 틱 가격이 지정가 이하일 때 그 틱 가격으로
            return price if price <= (order.limit_price or 0) else None
        # 하한가 틱에서는 매도가 체결되지 않는다고 본다
        if price <= lower_limit:
            return None
        if is_auction:
            return price
        # 시장가 매도: 틱 가격 − 슬리피지 (하한가 아래로 가지 않음)
        if order.order_type == "market":
            return max(slipped_price(price, "sell", self.costs), lower_limit)
        # 지정가 매도: 틱 가격이 지정가 이상일 때
        return price if price >= (order.limit_price or 0) else None

    def _apply(self, order: Order, cash_flow: int, qty: int) -> None:
        """체결을 현금·포지션에 반영한다. 매도는 평균 원가로 실현손익을 계산한다."""
        self._cash += cash_flow
        position = self.position(order.symbol)
        if order.side == "buy":
            position.qty += qty
            # 매수 원가 = 체결 금액 + 매수 수수료 (cash_flow 는 음수)
            position.cost += -cash_flow
        else:
            # 판 수량만큼의 원가를 비율로 덜어낸다 (전량이면 남은 원가 전부 → 반올림 찌꺼기가 남지 않게)
            cost_released = position.cost if qty == position.qty else round(position.cost * qty / position.qty)
            position.cost -= cost_released
            position.qty -= qty
            # 실현손익 = 매도 순대금 − 덜어낸 원가
            position.realized += cash_flow - cost_released
