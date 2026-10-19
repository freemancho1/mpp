"""실시간 엔진 리플레이 테스트: 배치와의 신호 일치, 긴급 정지, 모의 전용 실행, 한도 준수."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from mps.collect.storage import list_days, read_day
from mps.collect.synthetic import run_generation
from mps.common.calendar import TradingCalendar
from mps.common.config import SYNTHETIC, load_costs, load_model_config, load_paths, load_risk_limits, load_strategy
from mps.common.timeutil import kst, to_epoch_ns
from mps.engine.engine import Engine
from mps.engine.feed import ReplayFeed
from mps.engine.replay import LiveModeError, run_replay
from mps.execution.risk import RiskManager
from mps.execution.sim_broker import SimBroker
from mps.features.bars import build_bar_dataset
from mps.features.dataset import add_setup_onehot, build_event_dataset, model_columns, n_bars_per_day
from mps.features.features import compute_features, feature_columns
from mps.models.meta import MetaModel
from mps.models.setups import detect_setups
from mps.notify.notifier import LogNotifier

pytestmark = pytest.mark.slow

CAL = TradingCalendar.from_config()
COSTS = load_costs()
LIMITS = load_risk_limits()
ST = load_strategy()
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
    events = build_event_dataset(feats, ST, COSTS, CAL)
    days = list_days(paths["raw_ticks"], "005930")
    train = events[pd.to_datetime(events["day"]) < pd.Timestamp(days[25])]
    model = MetaModel(SPEC, model_columns(ST)).fit(train)
    yield {"root": root, "paths": paths, "daily": daily, "model": model, "days": days}
    mp.undo()


def _engine(world, day, model, kill: Path) -> tuple[Engine, SimBroker]:
    daily = world["daily"]
    broker = SimBroker(COSTS, LIMITS.trading_capital)
    prev = daily[pd.to_datetime(daily["day"]) < pd.Timestamp(day)]["close"].iloc[-1]
    broker.set_reference("005930", int(prev))
    risk = RiskManager(LIMITS, CAL, kill)
    eng = Engine(day, ["005930"], model, ST, COSTS, risk, CAL, broker, daily, LogNotifier())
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
    day = world["days"][28]
    eng, broker = _engine(world, day, StubModel(), tmp_path_factory.mktemp("k") / "KILL")
    asyncio.run(eng.run(_feed(world, day)))
    return eng, broker


def test_engine_trades_respect_limits(full_day_stub) -> None:
    eng, broker = full_day_stub
    assert 0 < len(eng.trades) <= LIMITS.max_trades_per_day
    for t in eng.trades:
        assert t["exit_ts"] <= CAL.force_close_at(t["exit_ts"].date()) + dt.timedelta(minutes=1)
    assert broker.position("005930").qty == 0                         # 장 마감 전 모두 청산
    assert broker.cash_now == LIMITS.trading_capital + sum(t["net_pnl"] for t in eng.trades)
    entries = [s for s in eng.signals if s["reason"] == "ok"]
    assert len(entries) >= len(eng.trades)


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
