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


class _Buffer:
    """정수 열 버퍼 (행 추가 전용, 필요하면 두 배로 늘린다). DataFrame 을 빠르게 다시 만들기 위해 쓴다."""

    def __init__(self, columns: list[str], capacity: int = 4096) -> None:
        self.columns = columns
        self.data = np.empty((capacity, len(columns)), dtype=np.int64)
        self.n = 0

    def append(self, values: list[int]) -> None:
        if self.n == len(self.data):
            self.data = np.concatenate([self.data, np.empty_like(self.data)])
        self.data[self.n] = values
        self.n += 1

    def frame(self, symbol: str) -> pd.DataFrame:
        df = pd.DataFrame(self.data[: self.n], columns=self.columns)
        df.insert(1, "symbol", symbol)
        return df


_TICK_INT = ["ts", "price", "qty", "side"]
_BOOK_INT = [c for c in ORDERBOOK_COLUMNS if c != "symbol"]


@dataclass
class SymbolState:
    """종목별 당일 상태."""

    symbol: str
    ticks: _Buffer = field(default_factory=lambda: _Buffer(_TICK_INT, 32768))
    book: _Buffer = field(default_factory=lambda: _Buffer(_BOOK_INT, 4096))
    last_price: int = 0
    plan: ExitPlan | None = None
    entry: dict[str, object] = field(default_factory=dict)
    buy_order: Order | None = None
    sell_order: Order | None = None
    realized_mark: int = 0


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
        hist = daily_history.assign(day=pd.to_datetime(daily_history["day"]))
        self.daily_history = hist[hist["day"] < pd.Timestamp(day)].reset_index(drop=True)
        self.open_ns = to_epoch_ns(calendar.session_open(day))
        self.n_bars = n_bars_per_day(calendar)
        self.force_idx = force_close_bar_idx(calendar)
        self.cutoff_idx = entry_cutoff_bar_idx(calendar)
        self.bars_done = 0
        self.state = {s: SymbolState(s) for s in symbols}
        self._carry_close: set[str] = set()   # 강제 청산을 쓸 때 전일에서 넘어온 포지션: 첫 체결에 청산
        self.signals: list[dict[str, object]] = []
        self.trades: list[dict[str, object]] = []
        self._io: list[tuple[str, tuple[object, ...]]] = []
        self._notes: list[tuple[str, str]] = []
        broker.on_fill(self._on_fill)
        self._restore_carry(carry or {})

    def _restore_carry(self, carry: dict[str, dict[str, object]]) -> None:
        """이월 포지션 복구 + 브로커 잔고 대조 + 새 거래일 갱신(전일까지의 일봉 값)."""
        ex, fp = self.strategy.exits, self.strategy.features
        for s in self.symbols:
            st = self.state[s]
            qty = self.broker.position(s).qty
            # 거래 손익 = 브로커 누적 실현손익 − 기준점. 브로커는 여러 날 이어 쓰므로 기준점을 지금 누적값으로 맞춘다
            # (이월 포지션이 있으면 아래에서 carry 의 기준점으로 바꾼다)
            st.realized_mark = self.broker.position(s).realized
            c = carry.get(s)
            stats = daily_stats_before(self.daily_history, fp, s, pd.Timestamp(self.day))
            if c is not None and qty <= 0:
                self._notes.append(("critical", f"{s}: 이월 청산 계획이 있지만 브로커 잔고가 없습니다. 계획을 버립니다"))
                continue
            if c is None and qty > 0:
                atr = stats["daily_atr"]
                self._notes.append(("critical", f"{s}: 청산 계획 없는 보유 {qty}주. 평균 원가 기준으로 새로 만듭니다"))
                if not (np.isfinite(atr) and atr > 0):
                    self._notes.append(("critical", f"{s}: 일 ATR 이 없어 청산 계획을 만들 수 없습니다. 수동 확인 필요"))
                    continue
                c = {"plan": ExitPlan.create(int(round(self.broker.position(s).avg_cost)), atr, ex,
                                             self.costs).to_state(),
                     "entry": {"setup": "unknown"}, "realized_mark": self.broker.position(s).realized}
            if c is None:
                continue
            st.plan = ExitPlan.from_state(dict(c["plan"]))  # type: ignore[arg-type]
            st.entry = dict(c["entry"])  # type: ignore[arg-type]
            st.realized_mark = int(c["realized_mark"])  # type: ignore[call-overload]
            st.plan.new_day(stats["daily_atr"], stats["prev_close"], stats["daily_ma"], ex, self.costs)
            if self.force_idx is not None:
                self._carry_close.add(s)
                self._notes.append(("critical", f"{s}: 전일 장 마감에 청산되지 않은 {qty}주. 첫 체결에 청산합니다"))
            else:
                self._notes.append(("info", f"{s}: 이월 보유 {qty}주, 손절가 {st.plan.stop:,} ({st.plan.stop_kind})"))

    def carry_out(self) -> dict[str, dict[str, object]]:
        """장 마감 기준 보유 상태 (다음 거래일 엔진의 carry 입력)."""
        out: dict[str, dict[str, object]] = {}
        for s, st in self.state.items():
            if st.plan is not None and self.broker.position(s).qty > 0:
                out[s] = {"plan": st.plan.to_state(), "entry": dict(st.entry), "realized_mark": st.realized_mark}
        return out

    # ----- 실행 -----

    async def run(self, feed: ReplayFeed) -> None:
        """피드를 끝까지 처리하고 남은 분봉을 닫는다."""
        async for ev in feed.events():
            await self.on_event(ev)
        await self._close_bars_until(self.open_ns + self.n_bars * _MIN_NS)
        for st in self.state.values():
            if self.broker.position(st.symbol).qty > 0:
                if self.force_idx is not None:
                    self._notes.append(("critical", f"{st.symbol}: 장 마감까지 청산되지 않은 포지션"
                                                    f" {self.broker.position(st.symbol).qty}주. 다음 거래일 첫 체결에 청산합니다"))
                elif st.plan is not None:
                    self._notes.append(("info", f"{st.symbol}: 보유 이월 {self.broker.position(st.symbol).qty}주,"
                                                f" 손절가 {st.plan.stop:,}"))
        # 당일 주문은 장 마감으로 만료된다: 미체결 주문을 취소하고 체결 콜백을 해제한다
        close_now = self.calendar.session_close(self.day)
        for order in self.broker.open_orders():
            await self.broker.cancel(order.order_id, close_now)
            self._io.append(("order", (order,)))
        self.broker.off_fill(self._on_fill)
        carry = self.carry_out()
        if self.ledger is not None:
            await asyncio.to_thread(self.ledger.save_carry, self.day, self.symbols, carry)
        await self._flush()

    async def on_event(self, ev: Event) -> None:
        await self._close_bars_until(ev.ts_ns)
        st = self.state[ev.symbol]
        if isinstance(ev, BookEvent):
            st.book.append([int(ev.row[c]) for c in _BOOK_INT])  # type: ignore[call-overload]
        else:
            st.ticks.append([ev.ts_ns, ev.price, ev.qty, ev.side])
            st.last_price = ev.price
            now = from_epoch_ns(ev.ts_ns)
            self.broker.on_trade(ev.symbol, now, ev.price, ev.qty, ev.side)
            await self._check_exit_on_tick(st, now, ev.price)
        await self._flush()

    # ----- 분봉 -----

    async def _close_bars_until(self, ts_ns: int) -> None:
        while self.bars_done < self.n_bars and self.open_ns + (self.bars_done + 1) * _MIN_NS <= ts_ns:
            k = self.bars_done
            self.bars_done += 1
            for s in self.symbols:
                await self._on_bar_close(self.state[s], k)

    def _features_now(self, st: SymbolState, k: int) -> pd.DataFrame:
        ticks = st.ticks.frame(st.symbol)
        book = st.book.frame(st.symbol)[list(ORDERBOOK_COLUMNS)]
        bars = build_bars(ticks, book, st.symbol, self.day, self.calendar).iloc[: k + 1]
        return compute_features(bars, self.daily_history[self.daily_history["symbol"] == st.symbol],
                                self.strategy.features, self.n_bars)

    async def _on_bar_close(self, st: SymbolState, k: int) -> None:
        if st.ticks.n == 0:
            return
        end_ts = self.open_ns + (k + 1) * _MIN_NS
        now = from_epoch_ns(end_ts)
        feats = await asyncio.to_thread(self._features_now, st, k)
        bar = feats.iloc[k]

        # 미체결 매수 잔량은 분봉이 끝나면 취소
        if st.buy_order is not None and not st.buy_order.is_terminal:
            await self.broker.cancel(st.buy_order.order_id, now)
            self._io.append(("order", (st.buy_order,)))
        # 보유 포지션 관리
        if st.plan is not None:
            if self.risk.must_liquidate(now):
                reason = "kill_switch" if self.risk.kill_switch_active() else "force_close"
                await self._sell_all(st, now, reason)
            else:
                st.plan.update_after_bar(int(bar["high"]), self.strategy.exits, self.costs)

        # 셋업 후보
        events = detect_setups(feats, self.strategy.setups)
        if events.empty:
            return
        now_ev = events[events["row"] == k]
        if now_ev.empty:
            return
        x = feats.iloc[now_ev["row"].to_numpy()][feature_columns(self.strategy.features)].reset_index(drop=True)
        cands = add_setup_onehot(pd.concat([now_ev.reset_index(drop=True), x], axis=1))
        pred = await asyncio.to_thread(self.model.predict, cands[model_columns(self.strategy)])
        cands = pd.concat([cands, pred], axis=1)

        busy = self.broker.position(st.symbol).qty > 0 or (st.buy_order is not None and not st.buy_order.is_terminal)
        pick = None if busy else choose_candidate(cands, self.strategy.entry)
        decision = None
        if pick is not None:
            decision = self.risk.check_entry(now, st.symbol, self._open_symbols(), self._unrealized())
        for idx, c in cands.iterrows():
            reason = "in_position" if busy else approval_reason(float(c["p_win"]), float(c["exp_ret"]),
                                                                self.strategy.entry)
            if idx == pick and decision is not None:
                reason = decision.reason
            elif reason == "ok":
                reason = "not_picked"
            self.signals.append({"end_ts": end_ts, "symbol": st.symbol, "setup": c["setup"],
                                 "p_win": float(c["p_win"]), "exp_ret": float(c["exp_ret"]), "reason": reason})
            self._io.append(("signal", (now, st.symbol, str(c["setup"]), float(c["p_win"]), float(c["exp_ret"]),
                                        reason == "ok", reason)))
        if pick is None or decision is None or not decision.allowed:
            return
        if k + 1 > self.cutoff_idx:
            return
        atr_d = float(bar["daily_atr"])
        if not (np.isfinite(atr_d) and atr_d > 0):
            return  # 일 ATR(전일까지)이 없으면 손절 폭을 정할 수 없다
        chosen = cands.loc[pick]
        est_entry = slipped_price(int(bar["close"]), "buy", self.costs)
        plan = ExitPlan.create(est_entry, atr_d, self.strategy.exits, self.costs)
        qty = self.risk.position_size(est_entry, plan.stop, float(chosen["p_win"]), self.broker.cash_now, self.costs)
        if qty <= 0:
            return
        order = Order(symbol=st.symbol, side="buy", qty=qty, order_type="market", created_at=now,
                      tag=f"entry:{chosen['setup']}")
        st.entry = {"setup": str(chosen["setup"]), "p_win": float(chosen["p_win"]), "exp_ret": float(chosen["exp_ret"]),
                    "daily_atr": atr_d, "decision_ts": end_ts}
        st.buy_order = await self.broker.submit(order, now)
        self._io.append(("order", (order,)))
        if order.is_terminal:
            self._notes.append(("warning", f"{st.symbol}: 매수 주문 거부 {order.reject_reason}"))

    # ----- 청산 -----

    async def _check_exit_on_tick(self, st: SymbolState, now: dt.datetime, price: int) -> None:
        if st.plan is None or (st.sell_order is not None and not st.sell_order.is_terminal):
            return
        reason = "carry_close" if st.symbol in self._carry_close else st.plan.check_price(price)
        if reason is None and self.risk.kill_switch_active():
            reason = "kill_switch"
        if reason is not None:
            await self._sell_all(st, now, reason)

    async def _sell_all(self, st: SymbolState, now: dt.datetime, reason: str) -> None:
        if st.sell_order is not None and not st.sell_order.is_terminal:
            return
        qty = self.broker.position(st.symbol).qty
        if qty <= 0:
            return
        order = Order(symbol=st.symbol, side="sell", qty=qty, order_type="market", created_at=now, tag=f"exit:{reason}")
        st.sell_order = await self.broker.submit(order, now)
        st.entry["exit_reason"] = reason
        self._carry_close.discard(st.symbol)
        self._io.append(("order", (order,)))
        if order.is_terminal:
            self._notes.append(("critical", f"{st.symbol}: 매도 주문 거부 {order.reject_reason}"))

    # ----- 체결 콜백 (동기) -----

    def _on_fill(self, order: Order, exe: Execution) -> None:
        st = self.state[order.symbol]
        self._io.append(("execution", (order.order_id, exe)))
        self._io.append(("order", (order,)))
        if order.side == "buy":
            if st.plan is None:
                self.risk.record_entry(exe.ts)
                e = st.entry
                st.plan = ExitPlan.create(exe.price, float(e["daily_atr"]), self.strategy.exits, self.costs)
                e["entry_ts"], e["entry_price"] = exe.ts, exe.price
                self._notes.append(("info", f"{order.symbol}: 진입 {exe.qty}주 @ {exe.price}"))
            return
        pos = self.broker.position(order.symbol)
        if pos.qty == 0:
            net = pos.realized - st.realized_mark
            st.realized_mark = pos.realized
            e = st.entry
            self.risk.record_exit(exe.ts, net, int(e.get("entry_price") or exe.price) * order.filled_qty)
            trade = {"symbol": order.symbol, "setup": e.get("setup", ""), "decision_ts": e.get("decision_ts"),
                     "entry_ts": e.get("entry_ts"), "exit_ts": exe.ts, "qty": order.filled_qty,
                     "entry_price": e.get("entry_price"), "exit_price": order.avg_price, "net_pnl": net,
                     "exit_reason": e.get("exit_reason", "")}
            self.trades.append(trade)
            self._io.append(("trade", (order.symbol, str(trade["setup"]), trade["entry_ts"] or exe.ts, exe.ts,
                                       int(trade["qty"]), float(trade["entry_price"] or 0), float(order.avg_price),
                                       int(net), str(trade["exit_reason"]))))
            self._notes.append(("info", f"{order.symbol}: 청산 {trade['exit_reason']} 순손익 {net:,}원"))
            st.plan, st.entry = None, {}

    # ----- 도우미 -----

    def _open_symbols(self) -> set[str]:
        out = set()
        for s, st in self.state.items():
            if self.broker.position(s).qty > 0 or (st.buy_order is not None and not st.buy_order.is_terminal):
                out.add(s)
        return out

    def _unrealized(self) -> int:
        total = 0
        for s, st in self.state.items():
            pos = self.broker.position(s)
            if pos.qty > 0 and st.last_price:
                total += pos.qty * st.last_price - pos.cost
        return total

    async def _flush(self) -> None:
        """쌓인 원장 기록·알림을 처리한다. 원장 기록은 스레드에서 돌린다."""
        io, self._io = self._io, []
        notes, self._notes = self._notes, []
        if self.ledger is not None and io:
            await asyncio.to_thread(self._write_ledger, io)
        for level, msg in notes:
            await self.notifier.send(level, msg)

    def _write_ledger(self, io: list[tuple[str, tuple[object, ...]]]) -> None:
        assert self.ledger is not None
        for kind, args in io:
            if kind == "order":
                self.ledger.record_order(*args)  # type: ignore[arg-type]
            elif kind == "execution":
                self.ledger.record_execution(*args)  # type: ignore[arg-type]
            elif kind == "signal":
                self.ledger.record_signal(*args)  # type: ignore[arg-type]
            elif kind == "trade":
                self.ledger.record_trade(*args)  # type: ignore[arg-type]
