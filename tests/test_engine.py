"""실시간 엔진 리플레이 테스트: 배치와의 신호 일치, 긴급 정지, 모의 전용 실행, 한도 준수, 장 마감 청산·이월 복구."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from mps.collect.storage import list_days, read_day
from mps.collect.synthetic import run_generation
from mps.common.calendar import TradingCalendar
from mps.common.config import (
    SYNTHETIC,
    load_costs,
    load_market,
    load_model_config,
    load_paths,
    load_risk_limits,
    load_strategy,
)
from mps.common.timeutil import kst, to_epoch_ns
from mps.engine.engine import Engine
from mps.engine.feed import ReplayFeed
from mps.engine.replay import LiveModeError, run_replay
from mps.execution.exits import ExitPlan
from mps.execution.ledger import Ledger
from mps.execution.orders import Order
from mps.execution.risk import RiskManager
from mps.execution.sim_broker import SimBroker
from mps.features.bars import build_bar_dataset
from mps.features.dataset import add_setup_onehot, build_event_dataset, model_columns, n_bars_per_day
from mps.features.features import compute_features, feature_columns
from mps.models.meta import MetaModel
from mps.models.setups import detect_setups
from mps.notify.notifier import LogNotifier

pytestmark = pytest.mark.slow

CAL = TradingCalendar.from_config()                   # 설정 기본값: 15:15 강제 청산 (당일 청산)
CAL_NO = TradingCalendar(load_market(), None)         # 강제 청산을 끈 경우 (여러 날 보유)
COSTS = load_costs()
LIMITS = load_risk_limits()
LIMITS_NO = dataclasses.replace(LIMITS, force_close_time=None)
ST = load_strategy()
# 여러 날 보유 시험용 넓은 청산 폭 (일 ATR 2배 손절, 3배 추적)
ST_W = dataclasses.replace(ST, exits=dataclasses.replace(ST.exits, hard_stop_atr=2.0, trail_atr=3.0, trail_min_pct=0.03,
                                                         breakeven_trigger_atr=1.5, tighten_trigger_atr=4.0,
                                                         tighten_trail_atr=2.0))
# 학습용: 30일 데이터 안에서 라벨이 완료되도록 청산 폭을 좁힌다
ST_T = dataclasses.replace(ST, exits=dataclasses.replace(ST.exits, hard_stop_atr=0.5, trail_atr=0.5,
                                                         trail_min_pct=0.002, tighten_trail_atr=0.3))
SPEC, _ = load_model_config()


class StubModel:
    """항상 높은 확률을 주는 모델 (엔진 흐름 시험용)."""

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"p_win": 0.9, "exp_ret": 0.01}, index=df.index)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    root = tmp_path_factory.mktemp("engine_root")
    mp = pytest.MonkeyPatch()
    mp.setenv("MPP_DATA_ROOT", str(root))
    run_generation("eng", n_days=30)
    paths = load_paths(dataset=SYNTHETIC, variant="eng")
    bars, daily = build_bar_dataset(paths["raw_ticks"], paths["raw_orderbook"], paths["bars"], "005930", CAL)
    feats = compute_features(bars, daily, ST.features, n_bars_per_day(CAL))
    events = build_event_dataset(feats, ST_T, COSTS, CAL)
    days = list_days(paths["raw_ticks"], "005930")
    train = events[pd.to_datetime(events["day"]) < pd.Timestamp(days[25])]
    model = MetaModel(SPEC, model_columns(ST)).fit(train)
    model.save(paths["models"] / "m1" / "final", extra={"version": "m1"})
    yield {"root": root, "paths": paths, "daily": daily, "model": model, "days": days}
    mp.undo()


def _engine(world, day, model, kill: Path, cal: TradingCalendar = CAL, broker: SimBroker | None = None,
            risk: RiskManager | None = None, carry=None, ledger=None, notifier=None,
            strategy=ST) -> tuple[Engine, SimBroker]:
    daily = world["daily"]
    broker = broker or SimBroker(COSTS, LIMITS.trading_capital)
    prev = daily[pd.to_datetime(daily["day"]) < pd.Timestamp(day)]["close"].iloc[-1]
    broker.set_reference("005930", int(prev))
    risk = risk or RiskManager(LIMITS_NO if cal is CAL_NO else LIMITS, cal, kill)
    eng = Engine(day, ["005930"], model, strategy, COSTS, risk, cal, broker, daily, notifier or LogNotifier(), ledger,
                 carry)
    return eng, broker


def _feed(world, day, until: dt.time | None = None) -> ReplayFeed:
    p = world["paths"]
    end = to_epoch_ns(kst(day, until)) if until else None
    return ReplayFeed(p["raw_ticks"], p["raw_orderbook"], ["005930"], day, end_ns=end)


def test_engine_signals_match_batch(world, tmp_path: Path) -> None:
    day = world["days"][27]
    eng, _ = _engine(world, day, world["model"], tmp_path / "KILL")
    asyncio.run(eng.run(_feed(world, day, dt.time(11, 30))))
    # 피드가 11:30 에 끝나므로, 11:30 에 끝나는 분봉까지만 배치와 비교할 수 있다
    cutoff = to_epoch_ns(kst(day, dt.time(11, 30)))

    # 배치: 하루 전체 데이터로 피처·셋업·예측을 만든 뒤 엔진이 닫은 분봉까지만 비교
    p = world["paths"]
    from mps.features.bars import build_bars

    bars = build_bars(read_day(p["raw_ticks"], "005930", day), read_day(p["raw_orderbook"], "005930", day),
                      "005930", day, CAL)
    daily = world["daily"]
    f = compute_features(bars, daily[pd.to_datetime(daily["day"]) < pd.Timestamp(day)], ST.features, 380)
    ev = detect_setups(f, ST.setups)
    ev = ev[ev["end_ts"] <= cutoff].reset_index(drop=True)
    x = f.iloc[ev["row"].to_numpy()][feature_columns(ST.features)].reset_index(drop=True)
    cands = add_setup_onehot(pd.concat([ev, x], axis=1))
    pred = world["model"].predict(cands[model_columns(ST)])

    got = pd.DataFrame(eng.signals)
    got = got[got["end_ts"] <= cutoff][["end_ts", "setup", "p_win", "exp_ret"]]
    exp = pd.concat([cands[["end_ts", "setup"]], pred], axis=1)
    assert len(got) == len(exp) > 0
    pd.testing.assert_frame_equal(got.reset_index(drop=True), exp.reset_index(drop=True), check_dtype=False)


@pytest.fixture(scope="module")
def full_day_stub(world, tmp_path_factory: pytest.TempPathFactory) -> tuple[Engine, SimBroker]:
    # 기본값(장중 청산 폭 + 15:15 강제 청산): 하루 안에 여러 번 거래가 끝나는 경우
    day = world["days"][28]
    eng, broker = _engine(world, day, StubModel(), tmp_path_factory.mktemp("k") / "KILL")
    asyncio.run(eng.run(_feed(world, day)))
    return eng, broker


def test_engine_trades_respect_limits_with_force_close(full_day_stub) -> None:
    eng, broker = full_day_stub
    assert 0 < len(eng.trades) <= LIMITS.max_trades_per_day
    for t in eng.trades:
        assert t["exit_ts"] <= CAL.force_close_at(t["exit_ts"].date()) + dt.timedelta(minutes=1)
    assert broker.position("005930").qty == 0                         # 강제 청산을 쓰면 장 마감 전 모두 청산
    assert broker.cash_now == LIMITS.trading_capital + sum(t["net_pnl"] for t in eng.trades)
    assert eng.carry_out() == {}
    entries = [s for s in eng.signals if s["reason"] == "ok"]
    assert len(entries) >= len(eng.trades)


@pytest.fixture(scope="module")
def two_days(world, tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    # 넓은 청산 폭(일 ATR 2배 손절) + 강제 청산 없음: 첫날 진입한 포지션이 다음 날로 넘어간다
    tmp = tmp_path_factory.mktemp("carry")
    d1, d2 = world["days"][27], world["days"][28]
    broker = SimBroker(COSTS, LIMITS.trading_capital)
    risk = RiskManager(LIMITS_NO, CAL_NO, tmp / "KILL")
    with Ledger(tmp / "ledger.sqlite") as ledger:
        e1, _ = _engine(world, d1, StubModel(), tmp / "KILL", cal=CAL_NO, broker=broker, risk=risk, ledger=ledger,
                        strategy=ST_W)
        asyncio.run(e1.run(_feed(world, d1)))
        carry = e1.carry_out()
        qty1 = broker.position("005930").qty
        saved_day, saved = ledger.load_carry()
        notifier = LogNotifier()
        e2, _ = _engine(world, d2, StubModel(), tmp / "KILL", cal=CAL_NO, broker=broker, risk=risk, carry=carry,
                        ledger=ledger, notifier=notifier, strategy=ST_W)
        start_plan = ExitPlan.from_state(dict(e2.state["005930"].plan.to_state())) if e2.state["005930"].plan else None
        asyncio.run(e2.run(_feed(world, d2)))
    return {"d1": d1, "d2": d2, "e1": e1, "e2": e2, "carry": carry, "qty1": qty1, "saved_day": saved_day,
            "saved": saved, "start_plan": start_plan, "broker": broker, "notifier": notifier}


def test_position_carries_to_next_day(two_days) -> None:
    t = two_days
    assert t["qty1"] > 0 and "005930" in t["carry"]                  # 장 마감에 청산하지 않았다
    assert not any(tr["exit_reason"] in ("force_close", "time") for tr in t["e1"].trades)
    end_stop = int(t["carry"]["005930"]["plan"]["stop"])
    assert t["start_plan"] is not None and t["start_plan"].stop >= end_stop   # 날이 바뀌어도 손절가를 내리지 않는다
    assert any(lv == "info" and "이월 보유" in msg for lv, msg in t["notifier"].sent)
    # 둘째 날 청산됐다면 그 거래의 진입은 첫날이다
    for tr in t["e2"].trades:
        if tr["entry_ts"] is not None and tr["entry_ts"].date() == t["d1"]:
            assert tr["exit_ts"].date() == t["d2"]
    pos = t["broker"].position("005930")
    assert (pos.qty > 0) == ("005930" in t["e2"].carry_out())


def test_carry_restored_from_ledger_matches_memory(two_days) -> None:
    # 재시작 상황: 첫날 장 마감 때 원장에 저장한 상태로 복구하면 메모리로 넘긴 것과 같아야 한다
    t = two_days
    assert t["saved_day"] == t["d1"]
    restored = t["saved"]["005930"]
    assert restored["plan"] == t["carry"]["005930"]["plan"]
    assert restored["entry"] == t["carry"]["005930"]["entry"]
    assert restored["realized_mark"] == t["carry"]["005930"]["realized_mark"]


def test_carry_reconciled_with_broker(world, tmp_path: Path) -> None:
    day = world["days"][28]
    plan = ExitPlan.create(61300, 1000.0, ST.exits, COSTS).to_state()
    carry = {"005930": {"plan": plan, "entry": {"setup": "orb"}, "realized_mark": 0}}
    eng, _ = _engine(world, day, StubModel(), tmp_path / "KILL", carry=carry)   # 브로커 잔고 없음
    assert eng.state["005930"].plan is None
    assert any(lv == "critical" for lv, _ in eng._notes)


def test_unclosed_position_is_liquidated_next_morning_with_force_close(world, tmp_path: Path) -> None:
    # 전일 장 마감에 청산되지 못한 포지션(하한가 등): 강제 청산을 쓰면 다음 날 첫 체결에 바로 판다
    day = world["days"][28]
    broker = SimBroker(COSTS, LIMITS.trading_capital)
    prev = int(world["daily"][pd.to_datetime(world["daily"]["day"]) < pd.Timestamp(day)]["close"].iloc[-1])
    broker.set_reference("005930", prev)
    asyncio.run(broker.submit(Order(symbol="005930", side="buy", qty=5, order_type="market",
                                    created_at=kst(day, dt.time(8, 0))), kst(day, dt.time(8, 0))))
    broker.on_market_trade("005930", kst(day, dt.time(8, 1)), prev, 1000, 1)
    assert broker.position("005930").qty == 5
    plan = ExitPlan.create(prev, 1000.0, ST.exits, COSTS).to_state()
    carry = {"005930": {"plan": plan, "entry": {"setup": "orb", "entry_price": prev}, "realized_mark": 0}}
    notifier = LogNotifier()
    eng, _ = _engine(world, day, StubModel(), tmp_path / "KILL", broker=broker, carry=carry, notifier=notifier)
    asyncio.run(eng.run(_feed(world, day, dt.time(9, 5))))
    assert broker.position("005930").qty == 0
    assert eng.trades[0]["exit_reason"] == "carry_close"
    assert eng.trades[0]["exit_ts"] < kst(day, dt.time(9, 1))
    assert any(lv == "critical" and "첫 체결에 청산" in msg for lv, msg in notifier.sent)


def test_trade_pnl_does_not_include_previous_days(world, tmp_path: Path) -> None:
    # 같은 브로커·리스크 관리자로 여러 날을 돌릴 때, 거래 손익에 이전 날 실현손익이 섞이면 안 된다
    # (브로커 Position.realized 는 누적, 엔진은 날마다 새로 만든다)
    broker = SimBroker(COSTS, LIMITS.trading_capital)
    risk = RiskManager(LIMITS, CAL, tmp_path / "KILL")
    per_day = []
    for day in world["days"][26:29]:
        eng, _ = _engine(world, day, StubModel(), tmp_path / "KILL", broker=broker, risk=risk)
        asyncio.run(eng.run(_feed(world, day)))
        assert broker.position("005930").qty == 0                      # 강제 청산으로 매일 정리
        day_pnl = sum(int(t["net_pnl"]) for t in eng.trades)
        assert risk.state is not None and risk.state.realized_pnl == day_pnl
        per_day.append((len(eng.trades), day_pnl))
    assert sum(n for n, _ in per_day[1:]) > 0                          # 둘째 날 이후에도 거래가 있어야 의미가 있다
    assert sum(p for _, p in per_day) == broker.cash_now - LIMITS.trading_capital


def test_replay_runs_consecutive_days(world, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPP_DATA_ROOT", str(world["root"]))
    out = run_replay("eng", "m1", day=world["days"][29], n_days=3)
    assert out["days"] == [d.isoformat() for d in world["days"][27:30]]
    led = Ledger(out["ledger"])
    days = [r[0] for r in led.query("SELECT DISTINCT day FROM carry ORDER BY day")]
    assert days == out["days"]


def test_kill_switch_prevents_orders(world, tmp_path: Path) -> None:
    day = world["days"][28]
    kill = tmp_path / "KILL"
    kill.write_text("stop")
    eng, broker = _engine(world, day, StubModel(), kill)
    asyncio.run(eng.run(_feed(world, day, dt.time(11, 0))))
    assert not broker._orders and not eng.trades
    assert any(s["reason"] == "kill_switch" for s in eng.signals)


def test_kill_switch_mid_session_liquidates(world, tmp_path: Path) -> None:
    day = world["days"][28]
    kill = tmp_path / "KILL"
    eng, broker = _engine(world, day, StubModel(), kill)

    async def go() -> None:
        stop_at: int | None = None
        async for ev in _feed(world, day).events():
            await eng.on_event(ev)
            if broker.position("005930").qty > 0 and not kill.exists():
                kill.write_text("stop")                          # 보유 중에 긴급 정지
                stop_at = eng.bars_done
            if stop_at is not None and eng.bars_done > stop_at + 60:  # 이후 1시간 동안 신규 진입 없는지 확인
                break
        await eng._flush()

    asyncio.run(go())
    assert kill.exists()
    assert broker.position("005930").qty == 0
    assert eng.trades and eng.trades[0]["exit_reason"] == "kill_switch"
    assert len(eng.trades) == 1                                    # 이후 신규 진입 없음


def test_replay_refuses_live_mode(world, config_dir: Path) -> None:
    (config_dir / "trading_mode.yaml").write_text("mode: live\n", encoding="utf-8")
    with pytest.raises(LiveModeError):
        run_replay("eng", "none", config_dir=config_dir)
