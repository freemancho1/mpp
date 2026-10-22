"""주문 상태 전이·리스크 한도·긴급 정지·포지션 크기·모의 브로커·원장 테스트."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
from pathlib import Path

import pytest

from mps.common.calendar import TradingCalendar
from mps.common.config import load_costs, load_market, load_risk_limits
from mps.common.timeutil import NaiveDatetimeError, kst
from mps.execution.ledger import Ledger
from mps.execution.orders import TERMINAL, Execution, Order, OrderStateError, OrderStatus
from mps.execution.risk import RiskManager
from mps.execution.sim_broker import SimBroker

CAL = TradingCalendar.from_config()
COSTS = load_costs()
LIMITS = load_risk_limits()
DAY = dt.date(2026, 10, 19)


def T(h: int, m: int, s: int = 0) -> dt.datetime:
    return kst(DAY, dt.time(h, m, s))


def _order(qty: int = 10, side: str = "buy", **kw: object) -> Order:
    return Order(symbol="005930", side=side, qty=qty, order_type=kw.pop("order_type", "market"),  # type: ignore[arg-type]
                 created_at=T(10, 0), **kw)  # type: ignore[arg-type]


def _exe(q: int, px: int = 61200) -> Execution:
    return Execution(ts=T(10, 1), price=px, qty=q)


# ===== 주문 상태 전이 =====

def test_accept_then_full_fill() -> None:
    o = _order()
    assert o.status == OrderStatus.PENDING_NEW
    o.accept(T(10, 0))
    o.fill(_exe(10))
    assert o.status == OrderStatus.FILLED and o.remaining == 0 and o.is_terminal


def test_partial_fills_then_fill() -> None:
    o = _order()
    o.accept(T(10, 0))
    o.fill(_exe(3, 61200))
    assert o.status == OrderStatus.PARTIALLY_FILLED and o.remaining == 7
    o.fill(_exe(4, 61300))
    assert o.status == OrderStatus.PARTIALLY_FILLED
    o.fill(_exe(3, 61300))
    assert o.status == OrderStatus.FILLED
    assert o.avg_price == pytest.approx((3 * 61200 + 7 * 61300) / 10)


def test_partial_then_cancel_keeps_filled_qty() -> None:
    o = _order()
    o.accept(T(10, 0))
    o.fill(_exe(4))
    o.cancel(T(10, 2))
    assert o.status == OrderStatus.CANCELED and o.filled_qty == 4 and o.remaining == 6


def test_reject_before_and_after_accept() -> None:
    a = _order()
    a.reject("insufficient_cash", T(10, 0))
    assert a.status == OrderStatus.REJECTED and a.reject_reason == "insufficient_cash"
    b = _order()
    b.accept(T(10, 0))
    b.reject("exchange", T(10, 0))
    assert b.status == OrderStatus.REJECTED


def test_overfill_rejected() -> None:
    o = _order(qty=5)
    o.accept(T(10, 0))
    with pytest.raises(OrderStateError):
        o.fill(_exe(6))
    assert o.filled_qty == 0 and o.status == OrderStatus.ACCEPTED


def test_fill_before_accept_rejected() -> None:
    with pytest.raises(OrderStateError):
        _order().fill(_exe(1))


def test_partially_filled_cannot_be_rejected() -> None:
    o = _order()
    o.accept(T(10, 0))
    o.fill(_exe(1))
    with pytest.raises(OrderStateError):
        o.reject("late", T(10, 3))


@pytest.mark.parametrize("terminal", sorted(TERMINAL, key=lambda s: s.value))
def test_terminal_states_allow_nothing(terminal: OrderStatus) -> None:
    o = _order(qty=1)
    if terminal == OrderStatus.FILLED:
        o.accept(T(10, 0)); o.fill(_exe(1))
    elif terminal == OrderStatus.CANCELED:
        o.accept(T(10, 0)); o.cancel(T(10, 0))
    else:
        o.reject("x", T(10, 0))
    for action in (lambda: o.accept(T(10, 5)), lambda: o.cancel(T(10, 5)),
                   lambda: o.reject("y", T(10, 5)), lambda: o.fill(_exe(1))):
        with pytest.raises(OrderStateError):
            action()


def test_pending_cannot_cancel_or_partially_fill() -> None:
    o = _order()
    with pytest.raises(OrderStateError):
        o.cancel(T(10, 0))


def test_order_validation() -> None:
    with pytest.raises(ValueError):
        _order(qty=0)
    with pytest.raises(ValueError):
        _order(order_type="limit")
    with pytest.raises(ValueError):
        _order(limit_price=61200)
    with pytest.raises(NaiveDatetimeError):
        Order(symbol="005930", side="buy", qty=1, order_type="market", created_at=dt.datetime(2026, 10, 19, 10))


# ===== 리스크 =====

@pytest.fixture
def risk(tmp_path: Path) -> RiskManager:
    return RiskManager(LIMITS, CAL, tmp_path / "KILL_SWITCH", capital=10_000_000)


def test_entry_allowed_in_normal_state(risk: RiskManager) -> None:
    assert risk.check_entry(T(10, 0), "005930", set()).allowed


def test_kill_switch_blocks_and_halts(risk: RiskManager) -> None:
    risk.kill_switch_path.write_text("stop")
    d = risk.check_entry(T(10, 0), "005930", set())
    assert not d.allowed and d.reason == "kill_switch"
    assert risk.must_liquidate(T(10, 0))
    risk.kill_switch_path.unlink()
    d2 = risk.check_entry(T(10, 1), "005930", set())
    assert not d2.allowed and d2.reason == "halted:kill_switch"   # 파일을 지워도 당일은 재개하지 않는다


def test_outside_session_blocked(risk: RiskManager) -> None:
    assert risk.check_entry(T(8, 59), "005930", set()).reason == "outside_session"
    assert risk.check_entry(T(15, 20), "005930", set()).reason == "outside_session"   # 종가 동시호가부터
    assert risk.check_entry(kst(dt.date(2026, 10, 18), dt.time(10, 0)), "005930", set()).reason == "outside_session"


def test_force_close_triggers_liquidation(risk: RiskManager) -> None:
    lim = dataclasses.replace(LIMITS, force_close_time="15:15")
    r = RiskManager(lim, TradingCalendar(load_market(), "15:15"), risk.kill_switch_path, capital=10_000_000)
    assert not r.must_liquidate(T(15, 14, 59))
    assert r.must_liquidate(T(15, 15))
    assert r.check_entry(T(15, 15), "005930", set()).reason == "outside_session"


def test_no_force_close_only_kill_switch_liquidates(risk: RiskManager) -> None:
    lim = dataclasses.replace(LIMITS, force_close_time=None)
    r = RiskManager(lim, TradingCalendar(load_market(), None), risk.kill_switch_path, capital=10_000_000)
    assert not r.must_liquidate(T(15, 19, 59))
    assert r.check_entry(T(15, 19), "005930", set()).allowed
    r.kill_switch_path.touch()
    assert r.must_liquidate(T(10, 0))


def test_max_trades_per_day(risk: RiskManager) -> None:
    for i in range(LIMITS.max_trades_per_day):
        assert risk.check_entry(T(10, i), "005930", set()).allowed
        risk.record_entry(T(10, i))
        risk.record_exit(T(10, i, 30), +1000, 1_000_000)
    assert risk.check_entry(T(11, 0), "005930", set()).reason == "max_trades_per_day"


def test_consecutive_losses_halt(risk: RiskManager) -> None:
    lim = dataclasses.replace(LIMITS, max_trades_per_day=10)
    r = RiskManager(lim, CAL, risk.kill_switch_path, capital=10_000_000)
    for i in range(lim.max_consecutive_losses - 1):
        r.record_entry(T(10, i)); r.record_exit(T(10, i, 30), -100, 100_000)
    r.record_entry(T(10, 5)); r.record_exit(T(10, 5, 30), +500, 100_000)  # 승리(0.5%)면 연속 손실 초기화
    assert r.check_entry(T(10, 6), "005930", set()).allowed
    for i in range(lim.max_consecutive_losses):
        r.record_entry(T(10, 10 + i)); r.record_exit(T(10, 10 + i, 30), -100, 100_000)
    d = r.check_entry(T(11, 0), "005930", set())
    assert not d.allowed and "consecutive_losses" in d.reason


def test_small_win_is_neutral_for_consecutive_losses(risk: RiskManager) -> None:
    lim = dataclasses.replace(LIMITS, max_trades_per_day=10, max_consecutive_losses=2)
    r = RiskManager(lim, CAL, risk.kill_switch_path, capital=10_000_000, min_win_return=0.001)
    r.record_entry(T(10, 0)); r.record_exit(T(10, 0, 30), -100, 100_000)
    r.record_entry(T(10, 1)); r.record_exit(T(10, 1, 30), +100, 100_000)   # 0.1% = 기준 이하 → 중립 (초기화 안 함)
    r.record_entry(T(10, 2)); r.record_exit(T(10, 2, 30), 0, 100_000)      # 본전 → 중립
    assert r.state is not None and r.state.consecutive_losses == 1
    r.record_entry(T(10, 3)); r.record_exit(T(10, 3, 30), -100, 100_000)
    d = r.check_entry(T(11, 0), "005930", set())
    assert not d.allowed and "consecutive_losses" in d.reason


def test_win_above_threshold_resets_streak(risk: RiskManager) -> None:
    r = RiskManager(dataclasses.replace(LIMITS, max_trades_per_day=10), CAL, risk.kill_switch_path,
                    capital=10_000_000, min_win_return=0.001)
    r.record_entry(T(10, 0)); r.record_exit(T(10, 0, 30), -100, 100_000)
    r.record_entry(T(10, 1)); r.record_exit(T(10, 1, 30), +101, 100_000)   # 0.101% > 0.1%
    assert r.state is not None and r.state.consecutive_losses == 0
    with pytest.raises(ValueError):
        r.record_exit(T(10, 2), -1, 0)


def test_daily_loss_limit_realized_and_unrealized(risk: RiskManager) -> None:
    limit = risk.daily_loss_limit()
    assert limit == 100_000                                           # 1천만 × 1%
    assert risk.check_entry(T(10, 0), "005930", set(), unrealized_pnl=-(limit - 1)).allowed
    assert risk.check_entry(T(10, 0), "005930", set(), unrealized_pnl=-limit).reason == "daily_loss_limit"
    assert risk.check_entry(T(10, 1), "005930", set()).reason == "halted:daily_loss_limit"


def test_daily_loss_from_realized_exit(risk: RiskManager) -> None:
    risk.record_entry(T(10, 0))
    risk.record_exit(T(10, 5), -risk.daily_loss_limit(), 1_000_000)
    assert not risk.check_entry(T(10, 6), "005930", set()).allowed


def test_new_day_resets_counters_but_not_kill_switch(risk: RiskManager) -> None:
    risk.record_entry(T(10, 0)); risk.record_exit(T(10, 1), -risk.daily_loss_limit(), 1_000_000)
    nxt = kst(dt.date(2026, 10, 20), dt.time(10, 0))
    assert risk.check_entry(nxt, "005930", set()).allowed
    risk.kill_switch_path.write_text("")
    assert not risk.check_entry(nxt, "005930", set()).allowed


def test_position_limits(risk: RiskManager) -> None:
    assert risk.check_entry(T(10, 0), "005930", {"005930"}).reason == "already_holding"
    assert risk.check_entry(T(10, 0), "000660", {"005930"}).reason == "max_concurrent_positions"


def test_no_bypass_api(risk: RiskManager) -> None:
    import inspect

    params = set(inspect.signature(risk.check_entry).parameters)
    assert params == {"now", "symbol", "open_symbols", "unrealized_pnl"}
    assert not any(w in n for n in dir(risk) for w in ("force", "override", "bypass", "ignore"))


# ===== 포지션 크기 =====

def test_position_size_risk_based(risk: RiskManager) -> None:
    # 위험 금액 = 1천만 × 0.002 × 1 = 20,000원, 주당 손절 폭 500원 → 40주
    assert risk.position_size(61300, 60800, p_win=0.7, cash=10_000_000, costs=COSTS) == 40
    # 신뢰도 배수 0.3/0.6 = 0.5 → 20주
    assert risk.position_size(61300, 60800, p_win=0.3, cash=10_000_000, costs=COSTS) == 20
    assert risk.position_size(61300, 60800, p_win=0.0, cash=10_000_000, costs=COSTS) == 0


def test_position_size_caps(risk: RiskManager) -> None:
    # 손절 폭이 작아도 비중 상한(1천만 / 61300 = 163주)을 넘지 않는다
    assert risk.position_size(61300, 61200, p_win=1.0, cash=10_000_000, costs=COSTS) == 163
    # 현금 상한: 100만원 → 16주 (수수료 포함 981,xxx원)
    assert risk.position_size(61300, 61200, p_win=1.0, cash=1_000_000, costs=COSTS) == 16
    assert risk.position_size(61300, 61200, p_win=1.0, cash=-5, costs=COSTS) == 0


def test_position_size_validation(risk: RiskManager) -> None:
    with pytest.raises(ValueError):
        risk.position_size(61300, 61300, 0.5, 10**7, COSTS)
    with pytest.raises(ValueError):
        risk.position_size(61300, 61000, 1.5, 10**7, COSTS)


# ===== 모의 브로커 =====

def _broker(cash: int = 10_000_000) -> SimBroker:
    b = SimBroker(COSTS, cash)
    b.set_reference("005930", 61200)
    return b


def _submit(b: SimBroker, o: Order) -> Order:
    return asyncio.run(b.submit(o, T(10, 0)))


def test_market_buy_fills_with_slippage_and_costs() -> None:
    b = _broker()
    o = _submit(b, _order(qty=10))
    assert o.status == OrderStatus.ACCEPTED
    exes = b.on_market_trade("005930", T(10, 0, 1), 61200, 1000, 1)
    assert [e.price for e in exes] == [61300] and o.status == OrderStatus.FILLED
    assert b.cash_now == 10_000_000 - 613000 - 91
    pos = b.position("005930")
    assert pos.qty == 10 and pos.cost == 613091


def test_participation_creates_partial_fills() -> None:
    b = _broker()
    o = _submit(b, _order(qty=10))
    b.on_market_trade("005930", T(10, 0, 1), 61200, 20, 1)     # 20 × 0.2 = 4주
    assert o.status == OrderStatus.PARTIALLY_FILLED and o.filled_qty == 4
    b.on_market_trade("005930", T(10, 0, 2), 61200, 3, -1)     # max(1, 0) = 1주
    assert o.filled_qty == 5
    b.on_market_trade("005930", T(10, 0, 3), 61200, 1000, 1)
    assert o.status == OrderStatus.FILLED


def test_limit_orders() -> None:
    b = _broker()
    o = _submit(b, _order(qty=5, order_type="limit", limit_price=61000))
    assert not b.on_market_trade("005930", T(10, 0, 1), 61100, 1000, 1)
    b.on_market_trade("005930", T(10, 0, 2), 61000, 1000, -1)
    assert o.status == OrderStatus.FILLED and o.executions[0].price == 61000


def test_buy_not_filled_at_upper_limit_and_sell_not_at_lower() -> None:
    b = _broker()
    lower, upper = b.limits("005930")
    o = _submit(b, _order(qty=5))
    assert not b.on_market_trade("005930", T(10, 0, 1), upper, 1000, 1)
    assert o.status == OrderStatus.ACCEPTED
    b.on_market_trade("005930", T(10, 0, 2), 61200, 1000, 1)
    s = _submit(b, _order(qty=5, side="sell"))
    assert not b.on_market_trade("005930", T(10, 0, 3), lower, 1000, -1)
    b.on_market_trade("005930", T(10, 0, 4), 61200, 1000, -1)
    assert s.status == OrderStatus.FILLED and s.executions[0].price == 61100


def test_auction_fills_market_orders_only_at_single_price() -> None:
    # 단일가(side 0): 시장가는 그 가격 그대로(슬리피지 없음), 지정가는 참여하지 않는다
    b = _broker()
    lim = _submit(b, _order(qty=1, order_type="limit", limit_price=61500))
    mkt = _submit(b, _order(qty=3))
    b.on_market_trade("005930", T(15, 30), 61200, 1000, 0)
    assert lim.status == OrderStatus.ACCEPTED
    assert mkt.status == OrderStatus.FILLED and mkt.executions[0].price == 61200
    # 종가 단일가에서 남은 청산 수량이 체결된다 (수량 상한은 접속매매와 같음: 10주 × 0.2 = 2주)
    s = _submit(b, _order(qty=3, side="sell"))
    b.on_market_trade("005930", T(15, 30), 61300, 10, 0)
    assert s.status == OrderStatus.PARTIALLY_FILLED and s.filled_qty == 2 and s.executions[0].price == 61300
    # 하한가 단일가에서는 매도가 체결되지 않는다
    lower, _ = b.limits("005930")
    assert not b.on_market_trade("005930", T(15, 30), lower, 1000, 0)


def test_rejections() -> None:
    b = _broker(cash=100_000)
    assert _submit(b, _order(qty=10)).reject_reason == "insufficient_cash"
    assert _submit(b, _order(qty=1, side="sell")).reject_reason == "insufficient_position"
    assert _submit(b, _order(qty=1, order_type="limit", limit_price=61234)).reject_reason == "invalid_tick"
    assert _submit(b, _order(qty=1, order_type="limit", limit_price=90000)).reject_reason == "outside_price_limit"
    nb = SimBroker(COSTS, 10**7)
    assert _submit(nb, _order(qty=1)).reject_reason == "no_reference_price"


def test_round_trip_realized_pnl_matches_costs() -> None:
    from mps.common.costs import round_trip

    b = _broker()
    _submit(b, _order(qty=10))
    b.on_market_trade("005930", T(10, 0, 1), 61200, 1000, 1)           # 61300 매수
    _submit(b, _order(qty=10, side="sell"))
    b.on_market_trade("005930", T(10, 5), 61700, 1000, 1)              # 61600 매도
    pos = b.position("005930")
    assert pos.qty == 0 and pos.cost == 0
    assert pos.realized == round_trip(61300, 61600, 10, COSTS).net_pnl
    assert b.cash_now == 10_000_000 + pos.realized


def test_cancel_removes_open_order() -> None:
    b = _broker()
    o = _submit(b, _order(qty=10))
    b.on_market_trade("005930", T(10, 0, 1), 61200, 10, 1)
    asyncio.run(b.cancel(o.order_id, T(10, 1)))
    assert o.status == OrderStatus.CANCELED and not b.open_orders()
    assert not b.on_market_trade("005930", T(10, 2), 61200, 1000, 1)


def test_fill_callback_called() -> None:
    b = _broker()
    seen: list[tuple[str, int]] = []
    b.on_fill(lambda o, e: seen.append((o.order_id, e.qty)))
    o = _submit(b, _order(qty=3))
    b.on_market_trade("005930", T(10, 0, 1), 61200, 1000, 1)
    assert seen == [(o.order_id, 3)]


# ===== 원장 =====

def test_ledger_roundtrip(tmp_path: Path) -> None:
    with Ledger(tmp_path / "ledger" / "t.sqlite") as led:
        o = _order(qty=2)
        o.accept(T(10, 0))
        led.record_order(o)
        o.fill(_exe(2))
        led.record_order(o)
        led.record_execution(o.order_id, o.executions[0])
        led.record_signal(T(10, 0), "005930", "orb", 0.6, 0.001, True, "ok")
        led.record_trade("005930", "orb", T(10, 0), T(10, 30), 2, 61300, 61600, 100, "target")
        assert led.query("SELECT status, filled_qty FROM orders") == [("filled", 2)]
        assert led.query("SELECT ts FROM signals")[0][0].endswith("+09:00")
        assert led.query("SELECT COUNT(*) FROM executions") == [(1,)]


def test_ledger_carry_round_trip() -> None:
    led = Ledger(":memory:")
    assert led.load_carry() == (None, {})
    d1, d2 = dt.date(2026, 10, 19), dt.date(2026, 10, 20)
    entry = {"setup": "orb", "p_win": 0.7, "entry_ts": kst(d1, dt.time(10, 1)), "entry_price": 61300}
    led.save_carry(d1, ["005930", "000660"], {"005930": {"plan": {"stop": 61100}, "entry": entry, "realized_mark": 5}})
    led.save_carry(d2, ["005930", "000660"], {})                       # 둘째 날 장 마감: 보유 없음
    day, carry = led.load_carry(before=d2)
    assert day == d1 and set(carry) == {"005930"}                       # 보유 없던 종목은 복구하지 않는다
    assert carry["005930"]["entry"] == entry and carry["005930"]["realized_mark"] == 5
    assert led.load_carry() == (d2, {})
