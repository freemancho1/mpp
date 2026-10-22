"""실시간 의사결정 엔진 (단일 프로세스 asyncio).

처리 순서
- 이벤트(체결·호가)를 시간 순서로 받는다. 이벤트 시각이 분봉 끝 시각 이상이면 그 분봉을 먼저 닫는다
- 분봉을 닫을 때: 그날 지금까지의 체결·호가로 배치와 같은 함수(build_bars → compute_features →
  detect_setups)를 다시 부른다. 실시간·배치 피처가 같도록 구조적으로 보장하기 위해서다
  - 셋업 후보가 있으면 메타 모델로 p_win·exp_ret 을 구하고 choose_candidate → RiskManager → 수량 → 시장가 매수
  - 보유 중이면 긴급 정지·강제 청산(설정된 경우)을 확인하고 추적·본전 손절가를 올린다. 미체결 매수 잔량은 취소한다
- 체결 틱마다: 브로커가 미체결 주문을 체결하고, 보유 중이면 청산 조건(ExitPlan)·긴급 정지를 확인해 시장가 매도
- CPU 를 쓰는 피처·모델 계산과 원장 기록(SQLite)은 asyncio.to_thread 로 이벤트 루프 밖에서 돌린다

장 마감 청산과 이월
- 강제 청산 시각이 설정돼 있으면(리스크 계층, 기본 15:15) 그 시각 이후 분봉마다 시장가 청산을 낸다.
  접속매매에서 다 체결되지 않은 수량은 종가 단일가에서 체결된다 (모의 브로커 규칙)
- 그래도 남은 포지션(하한가·체결 부족)은 carry_out() 으로 넘기고(원장 carry 표에도 저장) critical 알림을 보낸다.
  다음 거래일 엔진은 강제 청산을 쓰는 경우 그 포지션을 첫 체결 틱에 바로 청산한다 (exit_reason carry_close)
- 강제 청산이 없으면(force_close_time null) 청산 조건이 충족될 때까지 여러 날 보유한다.
  carry 를 받을 때 전일까지의 일봉 값으로 ExitPlan.new_day 를 부른다
- 어느 경우든 carry 는 브로커 잔고와 대조한다 (불일치는 critical 알림. 청산 계획 없는 보유는 평균 원가 기준 계획을 새로 만든다)

백테스트와의 차이 (의도된 것)
- 진입·청산 체결은 다음 체결 틱 기준이다 (백테스트는 다음 분봉 시가·배리어 가격 기준)
- 수량은 결정 시점 가격으로 정한다 (백테스트는 다음 분봉 시가로 정한다)
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mps.collect.schema import ORDERBOOK_COLUMNS
from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, Strategy
from mps.common.costs import slipped_price
from mps.common.timeutil import from_epoch_ns, to_epoch_ns
from mps.engine.feed import BookEvent, Event, ReplayFeed
from mps.execution.exits import ExitPlan
from mps.execution.ledger import Ledger
from mps.execution.orders import Execution, Order
from mps.execution.risk import RiskManager
from mps.execution.sim_broker import SimBroker
from mps.features.bars import build_bars
from mps.features.dataset import add_setup_onehot, model_columns, n_bars_per_day
from mps.features.features import compute_features, daily_stats_before, feature_columns
from mps.features.labels import entry_cutoff_bar_idx, force_close_bar_idx
from mps.models.decision import approval_reason, choose_candidate
from mps.models.meta import MetaModel
from mps.models.setups import detect_setups
from mps.notify.notifier import Notifier

log = logging.getLogger(__name__)

_MIN_NS = 60 * 1_000_000_000


class _IntRowBuffer:
    """정수 열 버퍼 (행 추가 전용, 꽉 차면 두 배로 늘린다).

    분봉마다 그날 체결·호가 전체로 DataFrame 을 다시 만들기 때문에, 파이썬 리스트 대신
    미리 잡아 둔 numpy 배열에 이어 쓰고 필요할 때 한 번에 DataFrame 으로 바꾼다.
    """

    def __init__(self, columns: list[str], capacity: int = 4096) -> None:
        self.columns = columns
        self.data = np.empty((capacity, len(columns)), dtype=np.int64)
        self.n = 0   # 채워진 행 수

    def append(self, values: list[int]) -> None:
        if self.n == len(self.data):
            self.data = np.concatenate([self.data, np.empty_like(self.data)])
        self.data[self.n] = values
        self.n += 1

    def frame(self, symbol: str) -> pd.DataFrame:
        """채워진 행만 DataFrame 으로. symbol 열을 두 번째에 넣어 저장 스키마와 같은 꼴로 만든다."""
        frame = pd.DataFrame(self.data[: self.n], columns=self.columns)
        frame.insert(1, "symbol", symbol)
        return frame


# 버퍼에 담는 정수 열 (symbol 은 종목별 상태가 알고 있으므로 뺀다)
_TICK_INT_COLUMNS = ["ts", "price", "qty", "side"]
_BOOK_INT_COLUMNS = [column for column in ORDERBOOK_COLUMNS if column != "symbol"]


@dataclass
class SymbolState:
    """종목별 당일 상태."""

    symbol: str
    ticks: _IntRowBuffer = field(default_factory=lambda: _IntRowBuffer(_TICK_INT_COLUMNS, 32768))
    book: _IntRowBuffer = field(default_factory=lambda: _IntRowBuffer(_BOOK_INT_COLUMNS, 4096))
    last_price: int = 0                       # 마지막 체결가 (평가손익용)
    plan: ExitPlan | None = None              # 보유 중이면 청산 계획
    entry: dict[str, object] = field(default_factory=dict)   # 진입 정보 (셋업, 예측, 진입가 등. 거래 기록용)
    buy_order: Order | None = None            # 마지막 매수 주문
    sell_order: Order | None = None           # 마지막 매도 주문
    realized_mark: int = 0                    # 거래 손익 기준점 (브로커 누적 실현손익의 진입 전 값)


class Engine:
    """하루 단위 엔진.

    입력: day, symbols, model (학습된 MetaModel), strategy, costs, risk, calendar, broker (SimBroker),
          daily_history (day 이전 일봉), notifier, ledger (None 이면 기록하지 않음),
          carry (전 거래일에서 넘어온 보유 상태: 종목 → {"plan": ExitPlan 상태, "entry": dict, "realized_mark": int})
    """

    def __init__(self, day: dt.date, symbols: list[str], model: MetaModel, strategy: Strategy, costs: Costs,
                 risk: RiskManager, calendar: TradingCalendar, broker: SimBroker, daily_history: pd.DataFrame,
                 notifier: Notifier, ledger: Ledger | None = None,
                 carry: dict[str, dict[str, object]] | None = None) -> None:
        if not calendar.is_trading_day(day):
            raise ValueError(f"거래일이 아닙니다: {day}")
        self.day, self.symbols, self.model = day, symbols, model
        self.strategy, self.costs, self.risk, self.calendar = strategy, costs, risk, calendar
        self.broker, self.notifier, self.ledger = broker, notifier, ledger
        # 오늘보다 앞선 일봉만 남긴다 (당일 일봉은 장 마감 뒤에야 안다)
        history = daily_history.assign(day=pd.to_datetime(daily_history["day"]))
        self.daily_history = history[history["day"] < pd.Timestamp(day)].reset_index(drop=True)
        self.open_ns = to_epoch_ns(calendar.session_open(day))
        self.n_bars = n_bars_per_day(calendar)
        self.force_idx = force_close_bar_idx(calendar)     # 강제 청산 분봉 번호 (없으면 None)
        self.cutoff_idx = entry_cutoff_bar_idx(calendar)   # 진입 마감 분봉 번호
        self.bars_done = 0                                 # 지금까지 닫은 분봉 수
        self.state = {symbol: SymbolState(symbol) for symbol in symbols}
        self._carry_close: set[str] = set()   # 강제 청산을 쓸 때 전일에서 넘어온 포지션: 첫 체결에 청산
        self.signals: list[dict[str, object]] = []         # 판단 기록 (후보마다)
        self.trades: list[dict[str, object]] = []          # 완료된 거래
        self._ledger_records: list[tuple[str, tuple[object, ...]]] = []   # 원장에 쓸 것 (모았다가 한 번에)
        self._notes: list[tuple[str, str]] = []            # 보낼 알림 (등급, 내용)
        broker.on_fill(self._on_fill)
        self._restore_carry(carry or {})

    def _restore_carry(self, carry: dict[str, dict[str, object]]) -> None:
        """이월 포지션 복구 + 브로커 잔고 대조 + 새 거래일 갱신(전일까지의 일봉 값)."""
        exit_params, feature_params = self.strategy.exits, self.strategy.features
        for symbol in self.symbols:
            symbol_state = self.state[symbol]
            qty = self.broker.position(symbol).qty
            # 거래 손익 = 브로커 누적 실현손익 − 기준점. 브로커는 여러 날 이어 쓰므로 기준점을 지금 누적값으로 맞춘다
            # (이월 포지션이 있으면 아래에서 carry 의 기준점으로 바꾼다)
            symbol_state.realized_mark = self.broker.position(symbol).realized
            carried = carry.get(symbol)
            stats = daily_stats_before(self.daily_history, feature_params, symbol, pd.Timestamp(self.day))
            # 계획은 있는데 잔고가 없음: 계획을 버린다 (잔고가 기준)
            if carried is not None and qty <= 0:
                self._notes.append(("critical", f"{symbol}: 이월 청산 계획이 있지만 브로커 잔고가 없습니다. 계획을 버립니다"))
                continue
            # 잔고는 있는데 계획이 없음: 평균 원가로 새 계획을 만든다 (그래야 손절이 걸린다)
            if carried is None and qty > 0:
                atr = stats["daily_atr"]
                self._notes.append(("critical", f"{symbol}: 청산 계획 없는 보유 {qty}주. 평균 원가 기준으로 새로 만듭니다"))
                if not (np.isfinite(atr) and atr > 0):
                    self._notes.append(("critical", f"{symbol}: 일 ATR 이 없어 청산 계획을 만들 수 없습니다. 수동 확인 필요"))
                    continue
                carried = {"plan": ExitPlan.create(int(round(self.broker.position(symbol).avg_cost)), atr,
                                                   exit_params, self.costs).to_state(),
                           "entry": {"setup": "unknown"}, "realized_mark": self.broker.position(symbol).realized}
            if carried is None:
                continue
            symbol_state.plan = ExitPlan.from_state(dict(carried["plan"]))  # type: ignore[arg-type]
            symbol_state.entry = dict(carried["entry"])  # type: ignore[arg-type]
            symbol_state.realized_mark = int(carried["realized_mark"])  # type: ignore[call-overload]
            # 새 거래일: 전일까지의 일봉 값으로 일 ATR·추세 이탈을 갱신한다
            symbol_state.plan.new_day(stats["daily_atr"], stats["prev_close"], stats["daily_ma"], exit_params,
                                      self.costs)
            if self.force_idx is not None:
                # 당일 청산 방식인데 넘어온 포지션 = 어제 청산 실패분 → 오늘 첫 체결에 바로 판다
                self._carry_close.add(symbol)
                self._notes.append(("critical", f"{symbol}: 전일 장 마감에 청산되지 않은 {qty}주. 첫 체결에 청산합니다"))
            else:
                self._notes.append(("info", f"{symbol}: 이월 보유 {qty}주, 손절가 {symbol_state.plan.stop:,} "
                                            f"({symbol_state.plan.stop_kind})"))

    def carry_out(self) -> dict[str, dict[str, object]]:
        """장 마감 기준 보유 상태 (다음 거래일 엔진의 carry 입력)."""
        carry: dict[str, dict[str, object]] = {}
        for symbol, symbol_state in self.state.items():
            if symbol_state.plan is not None and self.broker.position(symbol).qty > 0:
                carry[symbol] = {"plan": symbol_state.plan.to_state(), "entry": dict(symbol_state.entry),
                                 "realized_mark": symbol_state.realized_mark}
        return carry

    # ----- 실행 -----

    async def run(self, feed: ReplayFeed) -> None:
        """피드를 끝까지 처리하고 남은 분봉을 닫는다."""
        async for event in feed.events():
            await self.on_event(event)
        # 체결이 끊겨도 마지막 분봉까지는 닫는다 (강제 청산 판정이 빠지지 않게)
        await self._close_bars_until(self.open_ns + self.n_bars * _MIN_NS)
        for symbol_state in self.state.values():
            held_qty = self.broker.position(symbol_state.symbol).qty
            if held_qty > 0:
                if self.force_idx is not None:
                    self._notes.append(("critical", f"{symbol_state.symbol}: 장 마감까지 청산되지 않은 포지션"
                                                    f" {held_qty}주. 다음 거래일 첫 체결에 청산합니다"))
                elif symbol_state.plan is not None:
                    self._notes.append(("info", f"{symbol_state.symbol}: 보유 이월 {held_qty}주,"
                                                f" 손절가 {symbol_state.plan.stop:,}"))
        # 당일 주문은 장 마감으로 만료된다: 미체결 주문을 취소하고 체결 콜백을 해제한다
        close_time = self.calendar.session_close(self.day)
        for order in self.broker.open_orders():
            await self.broker.cancel(order.order_id, close_time)
            self._ledger_records.append(("order", (order,)))
        self.broker.off_fill(self._on_fill)
        carry = self.carry_out()
        if self.ledger is not None:
            await asyncio.to_thread(self.ledger.save_carry, self.day, self.symbols, carry)
        await self._flush()

    async def on_event(self, ev: Event) -> None:
        """이벤트 1건 처리. 먼저 이 이벤트 시각까지 끝난 분봉을 모두 닫는다 (분봉 판단이 늦게 도착한 틱보다 앞선다)."""
        event = ev
        await self._close_bars_until(event.ts_ns)
        symbol_state = self.state[event.symbol]
        if isinstance(event, BookEvent):
            book_values = [int(event.row[column]) for column in _BOOK_INT_COLUMNS]  # type: ignore[call-overload]
            symbol_state.book.append(book_values)
        else:
            symbol_state.ticks.append([event.ts_ns, event.price, event.qty, event.side])
            symbol_state.last_price = event.price
            now = from_epoch_ns(event.ts_ns)
            # 1) 이 체결로 우리 미체결 주문이 체결되는지 (모의 브로커)
            self.broker.on_market_trade(event.symbol, now, event.price, event.qty, event.side)
            # 2) 보유 중이면 이 가격에서 청산 조건을 본다
            await self._check_exit_on_tick(symbol_state, now, event.price)
        await self._flush()

    # ----- 분봉 -----

    async def _close_bars_until(self, ts_ns: int) -> None:
        """끝 시각이 ts_ns 이하인 분봉을 차례로 닫는다 (여러 개가 한꺼번에 닫힐 수 있다)."""
        while self.bars_done < self.n_bars and self.open_ns + (self.bars_done + 1) * _MIN_NS <= ts_ns:
            bar_index = self.bars_done
            self.bars_done += 1
            for symbol in self.symbols:
                await self._on_bar_close(self.state[symbol], bar_index)

    def _features_now(self, symbol_state: SymbolState, bar_index: int) -> pd.DataFrame:
        """지금까지 받은 체결·호가로 배치와 같은 함수를 불러 0..bar_index 분봉 피처를 만든다 (블로킹, 스레드에서)."""
        ticks = symbol_state.ticks.frame(symbol_state.symbol)
        book = symbol_state.book.frame(symbol_state.symbol)[list(ORDERBOOK_COLUMNS)]
        # 아직 끝나지 않은 분봉은 잘라낸다 (미래 칸이 직전 값으로 채워져 피처에 섞이지 않게)
        bars = build_bars(ticks, book, symbol_state.symbol, self.day, self.calendar).iloc[: bar_index + 1]
        return compute_features(bars, self.daily_history[self.daily_history["symbol"] == symbol_state.symbol],
                                self.strategy.features, self.n_bars)

    async def _on_bar_close(self, symbol_state: SymbolState, bar_index: int) -> None:
        """분봉 하나가 끝났을 때: 미체결 매수 취소 → 보유 관리 → 셋업 후보 → 진입 판단."""
        if symbol_state.ticks.n == 0:
            return
        bar_end_ns = self.open_ns + (bar_index + 1) * _MIN_NS
        now = from_epoch_ns(bar_end_ns)
        features = await asyncio.to_thread(self._features_now, symbol_state, bar_index)
        bar = features.iloc[bar_index]

        # 미체결 매수 잔량은 분봉이 끝나면 취소 (오래된 신호로 늦게 사지 않게)
        if symbol_state.buy_order is not None and not symbol_state.buy_order.is_terminal:
            await self.broker.cancel(symbol_state.buy_order.order_id, now)
            self._ledger_records.append(("order", (symbol_state.buy_order,)))
        # 보유 포지션 관리: 긴급 정지·강제 청산이면 전량 매도, 아니면 고점 반영해 손절가 올리기
        if symbol_state.plan is not None:
            if self.risk.must_liquidate(now):
                reason = "kill_switch" if self.risk.kill_switch_active() else "force_close"
                await self._sell_all(symbol_state, now, reason)
            else:
                symbol_state.plan.update_after_bar(int(bar["high"]), self.strategy.exits, self.costs)

        # 셋업 후보: 이번에 닫힌 분봉에서 새로 생긴 이벤트만
        events = detect_setups(features, self.strategy.setups)
        if events.empty:
            return
        new_events = events[events["row"] == bar_index]
        if new_events.empty:
            return
        # 후보마다 결정 분봉의 피처 + 셋업 원-핫 → 메타 모델 예측
        candidate_features = (features.iloc[new_events["row"].to_numpy()][feature_columns(self.strategy.features)]
                              .reset_index(drop=True))
        candidates = add_setup_onehot(pd.concat([new_events.reset_index(drop=True), candidate_features], axis=1))
        predictions = await asyncio.to_thread(self.model.predict, candidates[model_columns(self.strategy)])
        candidates = pd.concat([candidates, predictions], axis=1)

        # 이미 보유 중이거나 매수 주문이 살아 있으면 새로 사지 않는다
        busy = (self.broker.position(symbol_state.symbol).qty > 0
                or (symbol_state.buy_order is not None and not symbol_state.buy_order.is_terminal))
        picked = None if busy else choose_candidate(candidates, self.strategy.entry)
        decision = None
        if picked is not None:
            decision = self.risk.check_entry(now, symbol_state.symbol, self._open_symbols(), self._unrealized())
        # 모든 후보의 판단 사유를 기록한다 (고른 후보는 리스크 판정 결과, 나머지는 승인 판정 결과)
        for candidate_index, candidate in candidates.iterrows():
            reason = "in_position" if busy else approval_reason(float(candidate["p_win"]), float(candidate["exp_ret"]),
                                                                self.strategy.entry)
            if candidate_index == picked and decision is not None:
                reason = decision.reason
            elif reason == "ok":
                reason = "not_picked"
            self.signals.append({"end_ts": bar_end_ns, "symbol": symbol_state.symbol, "setup": candidate["setup"],
                                 "p_win": float(candidate["p_win"]), "exp_ret": float(candidate["exp_ret"]),
                                 "reason": reason})
            self._ledger_records.append(("signal", (now, symbol_state.symbol, str(candidate["setup"]),
                                                    float(candidate["p_win"]), float(candidate["exp_ret"]),
                                                    reason == "ok", reason)))
        if picked is None or decision is None or not decision.allowed:
            return
        # 진입 분봉(다음 분봉)이 진입 마감 이후면 사지 않는다
        if bar_index + 1 > self.cutoff_idx:
            return
        daily_atr = float(bar["daily_atr"])
        if not (np.isfinite(daily_atr) and daily_atr > 0):
            return  # 일 ATR(전일까지)이 없으면 손절 폭을 정할 수 없다
        chosen = candidates.loc[picked]
        # 수량은 "지금 종가 + 매수 슬리피지" 로 예상한 진입가와 그 손절가로 정한다
        estimated_entry = slipped_price(int(bar["close"]), "buy", self.costs)
        plan = ExitPlan.create(estimated_entry, daily_atr, self.strategy.exits, self.costs)
        qty = self.risk.position_size(estimated_entry, plan.stop, float(chosen["p_win"]), self.broker.cash_now,
                                      self.costs)
        if qty <= 0:
            return
        order = Order(symbol=symbol_state.symbol, side="buy", qty=qty, order_type="market", created_at=now,
                      tag=f"entry:{chosen['setup']}")
        symbol_state.entry = {"setup": str(chosen["setup"]), "p_win": float(chosen["p_win"]),
                              "exp_ret": float(chosen["exp_ret"]), "daily_atr": daily_atr, "decision_ts": bar_end_ns}
        symbol_state.buy_order = await self.broker.submit(order, now)
        self._ledger_records.append(("order", (order,)))
        if order.is_terminal:
            self._notes.append(("warning", f"{symbol_state.symbol}: 매수 주문 거부 {order.reject_reason}"))

    # ----- 청산 -----

    async def _check_exit_on_tick(self, symbol_state: SymbolState, now: dt.datetime, price: int) -> None:
        """체결 틱마다 청산 조건 확인. 매도 주문이 이미 살아 있으면 다시 내지 않는다."""
        if symbol_state.plan is None or (symbol_state.sell_order is not None
                                         and not symbol_state.sell_order.is_terminal):
            return
        # 전일 청산 실패분은 조건과 상관없이 첫 체결에 판다
        reason = ("carry_close" if symbol_state.symbol in self._carry_close
                  else symbol_state.plan.check_price(price))
        if reason is None and self.risk.kill_switch_active():
            reason = "kill_switch"
        if reason is not None:
            await self._sell_all(symbol_state, now, reason)

    async def _sell_all(self, symbol_state: SymbolState, now: dt.datetime, reason: str) -> None:
        """보유 전량 시장가 매도 (중복 매도 주문 방지)."""
        if symbol_state.sell_order is not None and not symbol_state.sell_order.is_terminal:
            return
        qty = self.broker.position(symbol_state.symbol).qty
        if qty <= 0:
            return
        order = Order(symbol=symbol_state.symbol, side="sell", qty=qty, order_type="market", created_at=now,
                      tag=f"exit:{reason}")
        symbol_state.sell_order = await self.broker.submit(order, now)
        symbol_state.entry["exit_reason"] = reason
        self._carry_close.discard(symbol_state.symbol)
        self._ledger_records.append(("order", (order,)))
        if order.is_terminal:
            self._notes.append(("critical", f"{symbol_state.symbol}: 매도 주문 거부 {order.reject_reason}"))

    # ----- 체결 콜백 (동기) -----

    def _on_fill(self, order: Order, exe: Execution) -> None:
        """브로커가 체결을 알릴 때: 매수 첫 체결이면 청산 계획을 실제 체결가로 만들고, 전량 매도되면 거래를 닫는다."""
        execution = exe
        symbol_state = self.state[order.symbol]
        self._ledger_records.append(("execution", (order.order_id, execution)))
        self._ledger_records.append(("order", (order,)))
        if order.side == "buy":
            if symbol_state.plan is None:
                self.risk.record_entry(execution.ts)
                entry_info = symbol_state.entry
                # 예상가가 아니라 실제 첫 체결가로 손절·목표를 다시 정한다
                symbol_state.plan = ExitPlan.create(execution.price, float(entry_info["daily_atr"]),
                                                    self.strategy.exits, self.costs)
                entry_info["entry_ts"], entry_info["entry_price"] = execution.ts, execution.price
                self._notes.append(("info", f"{order.symbol}: 진입 {execution.qty}주 @ {execution.price}"))
            return
        position = self.broker.position(order.symbol)
        # 전량 팔렸을 때만 거래 하나가 끝난다 (부분 매도 중에는 기다린다)
        if position.qty == 0:
            # 이번 거래 손익 = 누적 실현손익 − 진입 전 기준점
            net_pnl = position.realized - symbol_state.realized_mark
            symbol_state.realized_mark = position.realized
            entry_info = symbol_state.entry
            self.risk.record_exit(execution.ts, net_pnl,
                                  int(entry_info.get("entry_price") or execution.price) * order.filled_qty)
            trade = {"symbol": order.symbol, "setup": entry_info.get("setup", ""),
                     "decision_ts": entry_info.get("decision_ts"), "entry_ts": entry_info.get("entry_ts"),
                     "exit_ts": execution.ts, "qty": order.filled_qty, "entry_price": entry_info.get("entry_price"),
                     "exit_price": order.avg_price, "net_pnl": net_pnl,
                     "exit_reason": entry_info.get("exit_reason", "")}
            self.trades.append(trade)
            self._ledger_records.append(("trade", (order.symbol, str(trade["setup"]),
                                                   trade["entry_ts"] or execution.ts, execution.ts, int(trade["qty"]),
                                                   float(trade["entry_price"] or 0), float(order.avg_price),
                                                   int(net_pnl), str(trade["exit_reason"]))))
            self._notes.append(("info", f"{order.symbol}: 청산 {trade['exit_reason']} 순손익 {net_pnl:,}원"))
            symbol_state.plan, symbol_state.entry = None, {}

    # ----- 도우미 -----

    def _open_symbols(self) -> set[str]:
        """보유 중이거나 매수 주문이 살아 있는 종목 (동시 보유 한도 판정용)."""
        open_symbols = set()
        for symbol, symbol_state in self.state.items():
            if (self.broker.position(symbol).qty > 0
                    or (symbol_state.buy_order is not None and not symbol_state.buy_order.is_terminal)):
                open_symbols.add(symbol)
        return open_symbols

    def _unrealized(self) -> int:
        """보유 포지션 평가손익 합 (원) = 수량 × 마지막 체결가 − 매수 원가."""
        total = 0
        for symbol, symbol_state in self.state.items():
            position = self.broker.position(symbol)
            if position.qty > 0 and symbol_state.last_price:
                total += position.qty * symbol_state.last_price - position.cost
        return total

    async def _flush(self) -> None:
        """쌓인 원장 기록·알림을 처리한다. 원장 기록은 스레드에서 돌린다."""
        records, self._ledger_records = self._ledger_records, []
        notes, self._notes = self._notes, []
        if self.ledger is not None and records:
            await asyncio.to_thread(self._write_ledger, records)
        for level, message in notes:
            await self.notifier.send(level, message)

    def _write_ledger(self, records: list[tuple[str, tuple[object, ...]]]) -> None:
        """원장(SQLite)에 차례로 쓴다 (블로킹, 스레드에서)."""
        assert self.ledger is not None
        for kind, args in records:
            if kind == "order":
                self.ledger.record_order(*args)  # type: ignore[arg-type]
            elif kind == "execution":
                self.ledger.record_execution(*args)  # type: ignore[arg-type]
            elif kind == "signal":
                self.ledger.record_signal(*args)  # type: ignore[arg-type]
            elif kind == "trade":
                self.ledger.record_trade(*args)  # type: ignore[arg-type]
