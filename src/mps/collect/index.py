"""수집 2-1단계: 지수 일봉 백필 → index_daily_bars 테이블. 2026-12-10 추가.

- 대상: kis.yaml index.codes (KIS 업종코드, 기본 KOSPI·KOSDAQ·KOSPI200)
- 기간: 오늘 - lookback_days ~ 일봉이 다 나온 마지막 날. 다시 받으면 기간 전체를 교체한다 (호출이 지수당 몇 번뿐이다)
- 이어 받기·저장: collect/keyed.py (collect_log dataset=index_daily, symbol 칸에 업종코드)
- 지수 분봉은 받지 않는다: KIS 지수 분봉 TR 은 최근 약 102분만 준다 (2026-12-10 실측).
  장중 지수 흐름은 지수 ETF 분봉(universe.yaml context_symbols: 069500, 229200)으로 대신한다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mps.collect.keyed import plan_keyed, run_keyed
from mps.collect.quotes import fetch_index_daily
from mps.collect.runtime import CollectResult
from mps.common.config import ConfigError, read_config
from mps.kis.rest import KisRestClient
from mps.store import Store

DATASET: str = "index_daily"


@dataclass(frozen=True)
class IndexSettings:
    """config/kis.yaml index."""

    codes: dict[str, str]          # 업종코드 → 이름 (화면 표시용)
    lookback_days: int             # 오늘부터 달력 기준 며칠 전까지


def load_index_settings(config_dir: Path | None = None) -> IndexSettings:
    """kis.yaml index 를 읽는다. 검증: 코드 1개 이상(4자리 숫자), lookback 양수."""
    data = read_config("kis.yaml", config_dir)
    try:
        section = data["index"]
        settings = IndexSettings(codes={str(code): str(name) for code, name in dict(section["codes"]).items()},
                                 lookback_days=int(section["lookback_days"]))
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"kis.yaml index 에 필수 항목이 없습니다: {e}") from e
    if not settings.codes or settings.lookback_days <= 0:
        raise ConfigError("index.codes 는 1개 이상, lookback_days 는 양수여야 합니다")
    bad = [code for code in settings.codes if not (len(code) == 4 and code.isdigit())]
    if bad:
        raise ConfigError(f"index.codes 는 4자리 업종코드여야 합니다 (YAML 에서 따옴표로 감싼다): {bad}")
    return settings


def plan_index(store: Store, codes: Sequence[str], end: dt.date) -> list[str]:
    """아직 end 까지 받지 않은 지수."""
    return plan_keyed(store, DATASET, codes, end)


def run_index(client: KisRestClient, store: Store, codes: Sequence[str], start: dt.date, end: dt.date,
              max_consecutive_errors: int) -> CollectResult:
    """지수 일봉(start~end)을 차례로 받아 저장한다. 출력: CollectResult."""
    return run_keyed(client, store, DATASET, codes, end,
                     fetch=lambda code: fetch_index_daily(client, code, start, end),
                     save=store.index_daily_bars.upsert_frame,
                     max_consecutive_errors=max_consecutive_errors, label="지수 일봉", progress_every=0)
