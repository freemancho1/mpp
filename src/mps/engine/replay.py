"""저장된 데이터로 실시간 엔진을 리플레이한다 (모의 브로커). 모의(paper) 모드에서만 실행한다.

여러 거래일을 이어서 돌리면 브로커·리스크 관리자·원장을 공유하고, 장 마감 때 보유 포지션을 다음 날 엔진에 넘긴다.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path

import pandas as pd

from mps.collect.storage import list_days
from mps.common.calendar import TradingCalendar
from mps.common.config import (
    SYNTHETIC,
    is_live,
    load_costs,
    load_paths,
    load_risk_limits,
    load_strategy,
    load_symbols,
)
from mps.engine.engine import Engine
from mps.engine.feed import ReplayFeed
from mps.execution.ledger import Ledger
from mps.execution.risk import RiskManager
from mps.execution.sim_broker import SimBroker
from mps.models.meta import MetaModel
from mps.models.training import new_version
from mps.notify.notifier import LogNotifier


class LiveModeError(RuntimeError):
    """실전 모드에서 모의 전용 기능을 실행하려 할 때 발생한다."""


def run_replay(
    variant: str,
    version: str,
    day: dt.date | None = None,
    config_dir: Path | None = None,
    speed: float | None = None,
    model_subdir: str = "final",
    n_days: int = 1,
) -> dict[str, object]:
    """synthetic/<variant> 데이터를 엔진으로 리플레이한다.

    입력: variant, version (학습 버전), day (마지막 리플레이 거래일, None 이면 데이터 마지막 날),
          speed (None 이면 최대 속도), n_days (day 까지 이어서 돌릴 거래일 수)
    출력: 요약 dict (리플레이 날짜, 신호 수, 거래, 실현 순손익, 마지막 날 이월 포지션, 원장 경로, 알림 수)
    긴급 정지 파일은 실제 데이터 루트의 kill_switch_file 경로를 그대로 본다 (리플레이 중에도 멈출 수 있게).
    """
    if is_live(config_dir):
        raise LiveModeError("trading_mode 가 live 입니다. 리플레이·모의 엔진은 paper 모드에서만 실행합니다")
    if n_days < 1:
        raise ValueError(f"n_days 는 1 이상이어야 합니다: {n_days}")
    paths = load_paths(config_dir, dataset=SYNTHETIC, variant=variant)
    real_root = load_paths(config_dir).data_root
    calendar = TradingCalendar.from_config(config_dir)
    strategy, costs, limits = load_strategy(config_dir), load_costs(config_dir), load_risk_limits(config_dir)
    symbols = [symbol.code for symbol in load_symbols(config_dir)]

    all_days = list_days(paths["raw_ticks"], symbols[0])
    day = day or all_days[-1]
    if day not in all_days:
        raise ValueError(f"데이터에 없는 거래일입니다: {day}")
    # day 까지 n_days 거래일 (그 앞 날짜는 데이터가 있는 만큼)
    last_position = all_days.index(day)
    run_days = all_days[max(0, last_position - n_days + 1): last_position + 1]
    model = MetaModel.load(paths["models"] / version / model_subdir)
    daily = pd.concat([pd.read_parquet(paths["bars"] / symbol / "daily.parquet") for symbol in symbols],
                      ignore_index=True)
    history = daily.assign(day=pd.to_datetime(daily["day"]))

    broker = SimBroker(costs, limits.trading_capital)
    risk = RiskManager(limits, calendar, real_root / limits.kill_switch_file,
                       min_win_return=strategy.entry.min_win_return)
    notifier = LogNotifier()
    ledger_name = f"replay-{run_days[0].isoformat()}-{run_days[-1].isoformat()}-{new_version()}.sqlite"
    ledger_path = paths["ledger"] / ledger_name
    signals: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    carry: dict[str, dict[str, object]] = {}
    with Ledger(ledger_path) as ledger:
        # 같은 브로커·리스크·원장을 이어 쓰며 하루씩 엔진을 돌린다 (보유는 carry 로 다음 날에 넘긴다)
        for run_day in run_days:
            # 장 시작 전: 전일 종가로 가격제한폭 기준을 정한다
            for symbol in symbols:
                previous = history[(history["symbol"] == symbol)
                                   & (history["day"] < pd.Timestamp(run_day))].sort_values("day")
                if previous.empty:
                    raise ValueError(f"{symbol}: {run_day} 이전 일봉이 없어 가격제한폭 기준을 정할 수 없습니다")
                broker.set_reference(symbol, int(previous["close"].iloc[-1]))
            engine = Engine(run_day, symbols, model, strategy, costs, risk, calendar, broker, daily, notifier, ledger,
                            carry)
            feed = ReplayFeed(paths["raw_ticks"], paths["raw_orderbook"], symbols, run_day, speed=speed)
            asyncio.run(engine.run(feed))
            signals.extend(engine.signals)
            trades.extend(engine.trades)
            carry = engine.carry_out()

    return {
        "day": run_days[-1].isoformat(),
        "days": [run_day.isoformat() for run_day in run_days],
        "n_signals": len(signals),
        "n_approved": sum(1 for signal in signals if signal["reason"] == "ok"),
        "trades": [{key: (str(value) if isinstance(value, dt.datetime) else value) for key, value in trade.items()}
                   for trade in trades],
        "net_pnl": int(sum(int(trade["net_pnl"]) for trade in trades)),
        "open_positions": {symbol: broker.position(symbol).qty for symbol in carry},
        "cash": broker.cash_now,
        "ledger": str(ledger_path),
        "notifications": len(notifier.sent),
    }
