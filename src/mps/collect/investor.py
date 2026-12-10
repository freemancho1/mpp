"""수집 3-1단계: 종목별 투자자 매매동향(일별) 백필 → investor_daily 테이블. 2026-12-10 추가.

- 대상: 활성 수집 대상(collect_targets) 종목. 분봉을 받는 종목의 수급만 피처로 쓰므로 그 종목만 받는다
  (universe 단계 뒤에 돌아야 그달 새 종목이 들어 있다)
- 기간: 오늘 - lookback_days ~ 끝 날짜. 끝 날짜는 "오늘을 뺀 마지막 거래일" 이다.
  장 마감 직후(15:45 routine)의 당일 투자자 값은 잠정치라 바뀔 수 있어 다음 날 받는다
- 다시 받으면 기간 전체를 교체한다 (잠정치가 확정치로 바뀌어도 맞춰진다)
- 이어 받기·저장: collect/keyed.py (collect_log dataset=investor)
- D일 값은 D일 장 마감 뒤에야 알 수 있다. 학습에서 D일 장중 판단에는 D-1일까지만 쓴다 (CLAUDE.md 6절)
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mps.collect.keyed import plan_keyed, run_keyed
from mps.collect.quotes import fetch_investor_daily
from mps.collect.runtime import CollectResult, last_complete_day
from mps.common.config import ConfigError, read_config
from mps.common.timeutil import to_kst
from mps.kis.rest import KisRestClient
from mps.store import Store

DATASET: str = "investor"


@dataclass(frozen=True)
class InvestorSettings:
    """config/kis.yaml investor."""

    lookback_days: int             # 오늘부터 달력 기준 며칠 전까지


def load_investor_settings(config_dir: Path | None = None) -> InvestorSettings:
    """kis.yaml investor 를 읽는다. 검증: lookback 양수."""
    data = read_config("kis.yaml", config_dir)
    try:
        settings = InvestorSettings(lookback_days=int(data["investor"]["lookback_days"]))
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"kis.yaml investor 에 필수 항목이 없습니다: {e}") from e
    if settings.lookback_days <= 0:
        raise ConfigError("investor.lookback_days 는 양수여야 합니다")
    return settings


def investor_end(now: dt.datetime, blackout_end: dt.time) -> dt.date:
    """투자자 매매동향을 받을 끝 날짜: 데이터가 다 나온 마지막 날이 오늘이면 그 전날 (당일 값은 잠정치)."""
    end = last_complete_day(now, blackout_end)
    return end - dt.timedelta(days=1) if end == to_kst(now).date() else end


def plan_investor(store: Store, symbols: Sequence[str], end: dt.date) -> list[str]:
    """아직 end 까지 받지 않은 종목."""
    return plan_keyed(store, DATASET, symbols, end)


def run_investor(client: KisRestClient, store: Store, symbols: Sequence[str], start: dt.date, end: dt.date,
                 max_consecutive_errors: int) -> CollectResult:
    """종목별 투자자 매매동향(start~end)을 차례로 받아 저장한다. 출력: CollectResult."""
    return run_keyed(client, store, DATASET, symbols, end,
                     fetch=lambda symbol: fetch_investor_daily(client, symbol, start, end),
                     save=store.investor_daily.upsert_frame,
                     max_consecutive_errors=max_consecutive_errors, label="투자자 매매동향")
