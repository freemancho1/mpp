"""월별 학습 종목군 테스트: 미래 정보 누출, 순위, 제외 규칙."""

from __future__ import annotations

import dataclasses
import datetime as dt

import pandas as pd

from mps.collect import universe
from mps.common.timeutil import kst, to_epoch_ns

S = dataclasses.replace(universe.load_universe_settings(), top_n=2, window_days=3, min_history_days=3, min_price=1000)
DAYS = [d.date() for d in pd.bdate_range("2026-08-20", "2026-10-20")]


def _daily(values: dict[str, float], days: list[dt.date] = DAYS, close: int = 5000) -> pd.DataFrame:
    rows = []
    for sym, v in values.items():
        for d in days:
            rows.append({"ts": to_epoch_ns(kst(d, dt.time(15, 30))), "symbol": sym, "open": close, "high": close,
                         "low": close, "close": close, "volume": 10, "value": int(v), "adjusted": True})
    return pd.DataFrame(rows)


def test_ranks_by_trailing_average_value() -> None:
    df = _daily({"A": 300, "B": 200, "C": 100})
    m = universe.month_first_days(DAYS, dt.date(2026, 9, 1), dt.date(2026, 10, 31))
    assert m == [dt.date(2026, 9, 1), dt.date(2026, 10, 1)]
    u = universe.monthly_universe(df, m, S)
    assert u[u["month"] == m[0]]["symbol"].tolist() == ["A", "B"]
    assert u["rank"].tolist() == [1, 2, 1, 2]


def test_no_future_information() -> None:
    # 10월 1일 이후 C 의 거래대금이 폭증해도 10월 종목군에는 영향이 없어야 한다
    base = _daily({"A": 300, "B": 200, "C": 100})
    m = [dt.date(2026, 10, 1)]
    before = universe.monthly_universe(base, m, S)
    future = base.copy()
    future.loc[(future["symbol"] == "C") & (future["ts"] >= to_epoch_ns(kst(m[0], dt.time(9, 0)))), "value"] = 10**12
    after = universe.monthly_universe(future, m, S)
    pd.testing.assert_frame_equal(before, after)
    # 그달 첫날 자체의 일봉(15:30 확정)도 쓰지 않는다
    sameday = base.copy()
    sameday.loc[(sameday["symbol"] == "C") & (sameday["ts"] == to_epoch_ns(kst(m[0], dt.time(15, 30)))),
                "value"] = 10**12
    pd.testing.assert_frame_equal(before, universe.monthly_universe(sameday, m, S))


def test_excludes_short_history_low_price_and_preferred() -> None:
    m = [dt.date(2026, 10, 1)]
    df = pd.concat([_daily({"A": 300, "B": 200}), _daily({"NEW": 900}, DAYS[-18:]),  # 9월 말 상장, 10월 1일 전 이력 4거래일
                    _daily({"CHEAP": 800}, close=900), _daily({"PREF": 700})])
    s = dataclasses.replace(S, min_history_days=10, top_n=5)
    u = universe.monthly_universe(df, m, s)
    assert set(u["symbol"]) == {"A", "B", "PREF"}
    u2 = universe.monthly_universe(df, m, dataclasses.replace(s, exclude_preferred=True), preferred={"PREF"})
    assert set(u2["symbol"]) == {"A", "B"}


def test_union_ordered_by_best_rank() -> None:
    u = pd.DataFrame({"month": [1, 1, 2, 2], "symbol": ["A", "B", "C", "A"], "rank": [1, 2, 1, 2],
                      "avg_value": [0, 0, 0, 0]})
    assert universe.union_symbols(u) == ["A", "C", "B"]
    assert universe.union_symbols(u, ("069500", "C")) == ["069500", "C", "A", "B"]


def test_trading_days_from_daily() -> None:
    assert universe.trading_days_from_daily(_daily({"A": 1})) == DAYS
