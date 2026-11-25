"""수집 3단계: 월별 학습 종목군 선정 → universe_members, collect_targets.

선정 규칙 (config/universe.yaml)
- 매월 첫 거래일 M 마다, M **이전** 날짜의 일봉만 쓴다 (M 당일 일봉은 장이 끝나야 알 수 있으므로 뺀다)
- 후보: 마스터 그룹(기본 ST 주권) 종목. exclude_preferred 면 우선주 제외
- 직전 window_days 거래일 평균 거래대금 상위 top_n. 상장 기록 min_history_days 미만, 직전 종가 min_price 미만은 제외
결과 반영
- universe_members: 달마다 통째 교체 (계산 결과라 다시 만들 수 있다)
- collect_targets: source=universe 를 저장된 모든 달의 합집합으로 맞추고, source=context 를 context_symbols 로 맞춘다

알려진 한계: 종목 마스터는 받은 날 기준이라 그 전에 상장폐지된 종목은 후보에 없다 (생존 편향).
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mps.common.config import ConfigError, read_config
from mps.store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class UniverseSettings:
    """config/universe.yaml."""

    groups: tuple[str, ...]
    top_n: int
    window_days: int
    min_history_days: int
    min_price: int
    exclude_preferred: bool
    context_symbols: tuple[str, ...]


def load_universe_settings(config_dir: Path | None = None) -> UniverseSettings:
    """universe.yaml 을 읽는다. 검증: 양수, min_history_days ≥ window_days."""
    data = read_config("universe.yaml", config_dir)
    try:
        settings = UniverseSettings(
            groups=tuple(str(group) for group in data["groups"]),
            top_n=int(data["top_n"]), window_days=int(data["window_days"]),
            min_history_days=int(data["min_history_days"]), min_price=int(data["min_price"]),
            exclude_preferred=bool(data["exclude_preferred"]),
            context_symbols=tuple(str(code) for code in data.get("context_symbols") or ()))
    except (KeyError, TypeError) as e:
        raise ConfigError(f"universe.yaml 에 필수 항목이 없습니다: {e}") from e
    if (not settings.groups or min(settings.top_n, settings.window_days) <= 0
            or settings.min_history_days < settings.window_days or settings.min_price < 0):
        raise ConfigError("universe.yaml 값이 잘못되었습니다 (양수, min_history_days ≥ window_days)")
    return settings


def month_first_days(trading_days: list[dt.date], start: dt.date, end: dt.date) -> list[dt.date]:
    """각 달의 첫 거래일 중 start~end 에 드는 것.

    첫 거래일은 전체 거래일에서 먼저 구하고 기간으로 거른다. start 가 달 중간이면 그 달은 빠진다
    (먼저 거르면 달 중간의 날을 그 달 첫 거래일로 잘못 고른다).
    """
    first_by_month: dict[tuple[int, int], dt.date] = {}
    for day in sorted(trading_days):
        first_by_month.setdefault((day.year, day.month), day)
    return sorted(day for day in first_by_month.values() if start <= day <= end)


def select_month(daily: pd.DataFrame, month_start: dt.date, settings: UniverseSettings) -> pd.DataFrame:
    """한 달의 종목군.

    입력: daily (symbol, date, close, value 를 가진 일봉. 후보 종목만), month_start (그 달 첫 거래일)
    출력: symbol, rank(1부터), avg_value(원, 반올림), last_close(원) — rank 순
    """
    # 미래 정보 차단: month_start 당일 이후 일봉은 그날 장 시작 전에 알 수 없다
    known = daily[daily["date"] < month_start].sort_values(["symbol", "date"], kind="stable")
    by_symbol = known.groupby("symbol", sort=False)
    recent = by_symbol.tail(settings.window_days).groupby("symbol", sort=False)
    stats = pd.DataFrame({
        "history_days": by_symbol.size(),            # 상장 후 기록 일수
        "avg_value": recent["value"].mean(),          # 직전 window 평균 거래대금
        "last_close": by_symbol["close"].last(),      # 직전 거래일 종가
    })
    # 신규 상장(기록 부족)과 저가주는 뺀다
    stats = stats[(stats["history_days"] >= settings.min_history_days) & (stats["last_close"] >= settings.min_price)]
    # 같은 평균이면 종목코드 순으로 정해 실행마다 결과가 같게 한다
    top = (stats.rename_axis("symbol").reset_index()
           .sort_values(["avg_value", "symbol"], ascending=[False, True], kind="stable").head(settings.top_n))
    return pd.DataFrame({
        "symbol": top["symbol"].to_numpy(),
        "rank": range(1, len(top) + 1),
        "avg_value": top["avg_value"].round().astype("int64").to_numpy(),
        "last_close": top["last_close"].astype("int64").to_numpy(),
    })


def build_universe(store: Store, settings: UniverseSettings, start: dt.date, end: dt.date) -> dict[str, int]:
    """start~end 의 월별 종목군을 계산해 저장하고 수집 대상을 맞춘다.

    출력: {"months": 계산한 달 수, "union": 종목군 합집합 크기, "disabled": 대상에서 꺼진 수}
    거래일은 저장된 후보 일봉 날짜에서 구한다 (daily 단계가 먼저 돌아야 한다).
    """
    candidates = store.instruments.symbols(settings.groups)
    if settings.exclude_preferred:
        preferred = store.instruments.preferred_symbols()
        candidates = [symbol for symbol in candidates if symbol not in preferred]
    daily = store.daily_bars.read_frame(candidates)
    if daily.empty:
        raise ValueError("후보 종목 일봉이 없습니다. collect.py master → daily 를 먼저 실행하세요")
    months = month_first_days(sorted(set(daily["date"])), start, end)
    for month_start in months:
        members = select_month(daily, month_start, settings)
        store.universe.replace_month(month_start, members)
        log.info("종목군 %s: %d종목", month_start, len(members))
    union = store.universe.union_symbols()
    universe_sync = store.targets.sync_source("universe", union, note="월별 거래대금 상위")
    context_sync = store.targets.sync_source("context", settings.context_symbols, note="시장 맥락")
    return {"months": len(months), "union": len(union),
            "disabled": universe_sync["disabled"] + context_sync["disabled"]}
