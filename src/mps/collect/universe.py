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
    d = read_config("universe.yaml", config_dir)
    try:
        s = UniverseSettings(top_n=int(d["top_n"]), window_days=int(d["window_days"]),
                             min_history_days=int(d["min_history_days"]), min_price=int(d["min_price"]),
                             exclude_preferred=bool(d["exclude_preferred"]),
                             extra_minute_symbols=tuple(str(c) for c in d.get("extra_minute_symbols") or ()))
    except KeyError as e:
        raise ConfigError(f"universe.yaml 에 필수 항목이 없습니다: {e}") from e
    if min(s.top_n, s.window_days) <= 0 or s.min_history_days < s.window_days or s.min_price < 0:
        raise ConfigError("universe.yaml 값이 잘못되었습니다 (양수, min_history_days ≥ window_days)")
    return s


def month_first_days(trading_days: list[dt.date], start: dt.date, end: dt.date) -> list[dt.date]:
    """start~end 사이 각 달의 첫 거래일."""
    out: dict[tuple[int, int], dt.date] = {}
    for d in sorted(trading_days):
        if start <= d <= end:
            out.setdefault((d.year, d.month), d)
    return sorted(out.values())


def monthly_universe(daily: pd.DataFrame, month_days: list[dt.date], settings: UniverseSettings,
                     preferred: set[str] | None = None, open_time: dt.time = dt.time(9, 0)) -> pd.DataFrame:
    """월별 종목군.

    입력: daily (DAILY_COLUMNS, 여러 종목), month_days (매월 첫 거래일), preferred (우선주 코드, 제외할 때)
    출력: month(그달 첫 거래일), symbol, rank(1부터), avg_value(원, 직전 window 평균 거래대금) — month, rank 순
    각 달은 그달 첫 거래일 장 시작 전에 확정된 일봉(ts < 장 시작)만 쓴다.
    """
    cols = ["month", "symbol", "rank", "avg_value"]
    df = daily.sort_values(["symbol", "ts"], kind="stable")
    if settings.exclude_preferred and preferred:
        df = df[~df["symbol"].isin(preferred)]
    out = []
    for m in month_days:
        cutoff = to_epoch_ns(kst(m, open_time))
        past = df[df["ts"] < cutoff]
        g = past.groupby("symbol", sort=False)
        n = g.size()
        last = g.tail(settings.window_days).groupby("symbol", sort=False)
        stats = pd.DataFrame({"n": n, "avg_value": last["value"].mean(), "close": g["close"].last()})
        stats = stats[(stats["n"] >= settings.min_history_days) & (stats["close"] >= settings.min_price)]
        top = stats.sort_values(["avg_value"], ascending=False, kind="stable").head(settings.top_n)
        out.append(pd.DataFrame({"month": m, "symbol": top.index, "rank": range(1, len(top) + 1),
                                 "avg_value": top["avg_value"].round().astype("int64").to_numpy()}))
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)[cols]


def union_symbols(universe: pd.DataFrame, extra: tuple[str, ...] = ()) -> list[str]:
    """분봉 수집 대상: extra 를 맨 앞에, 이어서 기간 내 한 번이라도 종목군에 든 종목 (최고 순위 순, 같으면 코드 순)."""
    best = universe.groupby("symbol")["rank"].min().reset_index()
    ranked = best.sort_values(["rank", "symbol"], kind="stable")["symbol"].tolist()
    return list(dict.fromkeys([*extra, *ranked]))


def trading_days_from_daily(daily: pd.DataFrame) -> list[dt.date]:
    """일봉 ts 에서 거래일 목록 (KST 날짜)."""
    ts = pd.to_datetime(daily["ts"].unique(), unit="ns", utc=True).tz_convert(KST)
    return sorted({t.date() for t in ts})
