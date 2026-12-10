"""수집 2단계: 일봉 백필 → daily_bars 테이블.

- 대상: 마스터에서 kis.yaml daily.groups (기본 ST 주권) 종목 + 활성 수집 대상(collect_targets)
  수집 대상에 직접 넣은 ETF 등도 일봉이 있어야 학습에서 일 단위 피처를 만들 수 있어 함께 받는다
- 기간: 오늘 - lookback_days ~ 데이터가 다 나온 마지막 날
- 이어 받기: collect_log(daily) 에 그 끝 날짜 이후까지 ok/empty 로 남은 종목은 건너뛴다
  날이 바뀌면 끝 날짜가 늘어나므로 모든 종목을 다시 받는다 (수정주가가 바뀌었을 수 있어 기간 전체를 받는다)
  - 저장된 일봉이 요청 시작일보다 늦게 시작하면 같은 날이라도 다시 받는다 (lookback_days 를 늘린 경우.
    2026-12-09: 430 → 520 일로 늘렸는데 끝 날짜 기준만 보고 건너뛰었다). 신규 상장 종목도 다시 받지만 몇 종목이다
- 종목마다 받은 즉시 upsert + 기록을 한 트랜잭션으로 저장한다 (끊겨도 받은 종목은 완료 상태, collect/keyed.py)
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mps.collect.keyed import run_keyed
from mps.collect.quotes import fetch_daily
from mps.collect.runtime import CollectResult
from mps.common.config import ConfigError, read_config
from mps.kis.rest import KisRestClient
from mps.store import Store

log = logging.getLogger(__name__)

DATASET: str = "daily"
# 요청 시작일이 주말·연휴면 첫 일봉은 며칠 뒤다. 이만큼(달력 일) 늦게 시작하는 것까지는 기간을 다 받은 것으로 본다
START_SLACK_DAYS: int = 14


@dataclass(frozen=True)
class DailySettings:
    """config/kis.yaml daily."""

    lookback_days: int            # 오늘부터 달력 기준 며칠 전까지
    adjusted: bool                # 수정주가로 받을지
    groups: tuple[str, ...]       # 일봉을 받을 마스터 그룹코드


def load_daily_settings(config_dir: Path | None = None) -> DailySettings:
    """kis.yaml daily 를 읽는다. 검증: lookback 양수, 그룹 1개 이상."""
    data = read_config("kis.yaml", config_dir)
    try:
        section = data["daily"]
        settings = DailySettings(lookback_days=int(section["lookback_days"]), adjusted=bool(section["adjusted"]),
                                 groups=tuple(str(group) for group in section["groups"]))
    except (KeyError, TypeError) as e:
        raise ConfigError(f"kis.yaml daily 에 필수 항목이 없습니다: {e}") from e
    if settings.lookback_days <= 0 or not settings.groups:
        raise ConfigError("daily.lookback_days 는 양수, groups 는 1개 이상이어야 합니다")
    return settings


def daily_symbols(store: Store, groups: Sequence[str]) -> list[str]:
    """일봉을 받을 종목. 활성 수집 대상 먼저, 이어서 그룹 종목을 시가총액 큰 순서로.

    중간에 멈춰도 중요한 종목(맥락·직접 추가·대형주)이 먼저 받아져 있게 하려는 순서다.
    """
    by_cap = store.instruments.list({"group_code": list(groups)}, order_by=["-market_cap", "symbol"])
    return list(dict.fromkeys([*store.targets.active_symbols(), *(row["symbol"] for row in by_cap)]))


def plan_daily(store: Store, symbols: Sequence[str], end: dt.date, start: dt.date | None = None) -> list[str]:
    """아직 end 까지 받지 않았거나, start 가 주어졌을 때 저장된 일봉이 start 보다 늦게 시작하는 종목 (순서 유지)."""
    first = store.daily_bars.first_dates(symbols) if start is not None else {}
    pending: list[str] = []
    for symbol in symbols:
        latest = store.collect_log.latest_ok_date(DATASET, symbol)
        if latest is None or latest < end:
            pending.append(symbol)
        elif start is not None and symbol in first and first[symbol] > start + dt.timedelta(days=START_SLACK_DAYS):
            pending.append(symbol)
    return pending


def run_daily(client: KisRestClient, store: Store, symbols: Sequence[str], start: dt.date, end: dt.date,
              settings: DailySettings, max_consecutive_errors: int, progress_every: int = 50,
              on_progress: Callable[[str], None] | None = None) -> CollectResult:
    """symbols 의 일봉(start~end)을 차례로 받아 저장한다 (흐름은 keyed.run_keyed).

    멈추는 경우: 호출 한도 초과 지속, 네트워크 끊김, 종목 오류 연속 max_consecutive_errors 회
    출력: CollectResult (saved = 일봉이 있던 종목 수, empty = 일봉이 없던 종목 수)
    """
    return run_keyed(client, store, DATASET, symbols, end,
                     fetch=lambda symbol: fetch_daily(client, symbol, start, end, settings.adjusted),
                     save=lambda frame: store.daily_bars.upsert_frame(frame, settings.adjusted),
                     max_consecutive_errors=max_consecutive_errors, label="일봉", progress_every=progress_every,
                     on_progress=on_progress)
