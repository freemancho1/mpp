"""월별 학습 종목군 (거래대금 상위) 구성.

- 매월 첫 거래일 M 에 대해, M 이전(ts < M 장 시작) 일봉만으로 직전 window_days 거래일 평균 거래대금 상위 top_n 을 고른다
- 상장 기록이 min_history_days 미만이거나 직전 종가가 min_price 미만이면 뺀다
- 알려진 한계: 종목 마스터는 받은 날 기준이라 그 전에 상장폐지된 종목은 후보에 없다 (생존 편향)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mps.common.config import ConfigError, read_config
from mps.common.timeutil import KST, kst, to_epoch_ns


@dataclass(frozen=True)
class UniverseSettings:
    """config/universe.yaml."""

    top_n: int
    window_days: int
    min_history_days: int
    min_price: int
    exclude_preferred: bool
    extra_minute_symbols: tuple[str, ...] = ()


def load_universe_settings(config_dir: Path | None = None) -> UniverseSettings:
    """universe.yaml 을 읽는다. 검증: 양수, min_history_days ≥ window_days."""
    data = read_config("universe.yaml", config_dir)
    try:
        settings = UniverseSettings(
            top_n=int(data["top_n"]), window_days=int(data["window_days"]),
            min_history_days=int(data["min_history_days"]), min_price=int(data["min_price"]),
            exclude_preferred=bool(data["exclude_preferred"]),
            extra_minute_symbols=tuple(str(code) for code in data.get("extra_minute_symbols") or ()))
    except KeyError as e:
        raise ConfigError(f"universe.yaml 에 필수 항목이 없습니다: {e}") from e
    if (min(settings.top_n, settings.window_days) <= 0 or settings.min_history_days < settings.window_days
            or settings.min_price < 0):
        raise ConfigError("universe.yaml 값이 잘못되었습니다 (양수, min_history_days ≥ window_days)")
    return settings


def month_first_days(trading_days: list[dt.date], start: dt.date, end: dt.date) -> list[dt.date]:
    """start~end 사이 각 달의 첫 거래일."""
    first_day_by_month: dict[tuple[int, int], dt.date] = {}
    # 날짜 순으로 보며 (연, 월) 마다 처음 나온 날만 남긴다
    for day in sorted(trading_days):
        if start <= day <= end:
            first_day_by_month.setdefault((day.year, day.month), day)
    return sorted(first_day_by_month.values())


def monthly_universe(daily: pd.DataFrame, month_days: list[dt.date], settings: UniverseSettings,
                     preferred: set[str] | None = None, open_time: dt.time = dt.time(9, 0)) -> pd.DataFrame:
    """월별 종목군.

    입력: daily (DAILY_COLUMNS, 여러 종목), month_days (매월 첫 거래일), preferred (우선주 코드, 제외할 때)
    출력: month(그달 첫 거래일), symbol, rank(1부터), avg_value(원, 직전 window 평균 거래대금) — month, rank 순
    각 달은 그달 첫 거래일 장 시작 전에 확정된 일봉(ts < 장 시작)만 쓴다.
    """
    columns = ["month", "symbol", "rank", "avg_value"]
    # 종목별 시간 순으로 정렬해 두어야 tail(창)·last(직전 종가)가 바르게 나온다
    daily_sorted = daily.sort_values(["symbol", "ts"], kind="stable")
    if settings.exclude_preferred and preferred:
        daily_sorted = daily_sorted[~daily_sorted["symbol"].isin(preferred)]
    monthly_frames = []
    for month_first in month_days:
        # 시점 기준 구성: 그달 첫 거래일 장 시작 "전"에 확정된 일봉만 쓴다 (그날 일봉 ts=15:30 은 빠진다)
        cutoff_ns = to_epoch_ns(kst(month_first, open_time))
        known_daily = daily_sorted[daily_sorted["ts"] < cutoff_ns]
        by_symbol = known_daily.groupby("symbol", sort=False)
        # 상장 후 기록 일수, 직전 window 일 평균 거래대금, 직전 종가
        history_days = by_symbol.size()
        recent = by_symbol.tail(settings.window_days).groupby("symbol", sort=False)
        stats = pd.DataFrame({"n": history_days, "avg_value": recent["value"].mean(),
                              "close": by_symbol["close"].last()})
        # 신규 상장(기록 부족)과 저가주는 뺀다
        stats = stats[(stats["n"] >= settings.min_history_days) & (stats["close"] >= settings.min_price)]
        # 평균 거래대금 상위 top_n (같으면 원래 순서 유지)
        top = stats.sort_values(["avg_value"], ascending=False, kind="stable").head(settings.top_n)
        monthly_frames.append(pd.DataFrame({"month": month_first, "symbol": top.index, "rank": range(1, len(top) + 1),
                                            "avg_value": top["avg_value"].round().astype("int64").to_numpy()}))
    if not monthly_frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(monthly_frames, ignore_index=True)[columns]


def union_symbols(universe: pd.DataFrame, extra: tuple[str, ...] = ()) -> list[str]:
    """분봉 수집 대상: extra 를 맨 앞에, 이어서 기간 내 한 번이라도 종목군에 든 종목 (최고 순위 순, 같으면 코드 순)."""
    # 종목마다 기간 중 가장 좋았던 순위
    best_rank = universe.groupby("symbol")["rank"].min().reset_index()
    ranked = best_rank.sort_values(["rank", "symbol"], kind="stable")["symbol"].tolist()
    return list(dict.fromkeys([*extra, *ranked]))


def trading_days_from_daily(daily: pd.DataFrame) -> list[dt.date]:
    """일봉 ts 에서 거래일 목록 (KST 날짜)."""
    timestamps = pd.to_datetime(daily["ts"].unique(), unit="ns", utc=True).tz_convert(KST)
    return sorted({timestamp.date() for timestamp in timestamps})
