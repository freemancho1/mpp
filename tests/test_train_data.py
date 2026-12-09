"""train/data.py: 하루 칸 맞추기, 빈 칸 채우기, 점검(분봉 부족·전일 종가 없음·갭), 전일까지 일봉 통계."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.common.config import load_market
from mps.common.timeutil import kst
from mps.train.data import daily_stats, load_bars, session_slots, universe_pairs
from mps.train.settings import load_strategy, load_train_settings

DAY1, DAY2 = dt.date(2026, 3, 2), dt.date(2026, 3, 3)


def minute_frame(symbol: str, day: dt.date, closes: list[int], skip: set[int] = frozenset(),
                 open_first: int | None = None) -> pd.DataFrame:
    """칸 순서대로 종가를 받아 분봉을 만든다 (시가 = 직전 종가, 거래량 100). skip 칸은 봉이 없다."""
    slots = session_slots(load_market())
    rows = []
    previous = open_first if open_first is not None else closes[0]
    cumulative = 0
    for i, wall in enumerate(slots):
        close = closes[i] if i < len(closes) else closes[-1]
        if i in skip:
            previous = close
            continue
        cumulative += close * 100
        rows.append({"symbol": symbol, "ts": pd.Timestamp(kst(day, wall)), "open": previous,
                     "high": max(previous, close), "low": min(previous, close), "close": close,
                     "volume": 100, "acml_value": cumulative})
        previous = close
    return pd.DataFrame(rows)


def test_session_slots() -> None:
    slots = session_slots(load_market())
    assert len(slots) == 381
    assert slots[0] == dt.time(9, 0) and slots[379] == dt.time(15, 19) and slots[380] == dt.time(15, 30)


def test_load_bars_fills_gaps_with_last_known_price(store) -> None:
    store.minute_bars.upsert_frame(minute_frame("AAA", DAY1, [10_000] * 381))
    # 둘째 날: 첫 두 칸(09:00, 09:01)과 10번째 칸에 체결이 없다
    closes = [10_100 + 10 * i for i in range(381)]
    store.minute_bars.upsert_frame(minute_frame("AAA", DAY2, closes, skip={0, 1, 10}, open_first=10_100))
    bars, report = load_bars(store, ["AAA"], [DAY1, DAY2], load_market(), price_limit_rate=0.3)
    assert list(bars["date"].unique()) == [DAY2]          # 첫날은 전일 종가 용도
    assert len(bars) == 381 and report.kept == 1
    day = bars.set_index("slot")
    # 첫 체결(칸 2) 전 칸은 첫 체결 봉의 시가로, 거래량 0
    assert day.loc[0, "close"] == day.loc[2, "open"] and day.loc[0, "volume"] == 0 and day.loc[0, "filled"]
    # 중간 빈 칸은 직전 칸 종가 (그때 알 수 있던 마지막 가격)
    assert day.loc[10, "close"] == day.loc[9, "close"] == day.loc[10, "high"] == day.loc[10, "low"]
    assert day.loc[10, "acml_value"] == day.loc[9, "acml_value"]
    assert (day["prev_close"] == 10_000).all()
    assert day.loc[380, "ts"] == pd.Timestamp(kst(DAY2, dt.time(15, 30)))
    assert report.filled_share == pytest.approx(3 / 381)


def test_load_bars_drops_bad_days(store) -> None:
    for symbol in ("AAA", "BBB", "CCC"):
        store.minute_bars.upsert_frame(minute_frame(symbol, DAY2, [10_000] * 381))
    store.minute_bars.upsert_frame(minute_frame("AAA", DAY1, [10_000] * 381))
    store.minute_bars.upsert_frame(minute_frame("CCC", DAY1, [4_000] * 381))      # 둘째 날 시가 +150% → 분할 의심
    # 체결이 뜸한 날(50칸만)도 빼지 않는다: 하루 분봉 개수는 장이 끝나야 알 수 있다
    store.minute_bars.upsert_frame(minute_frame("DDD", DAY1, [10_000] * 381))
    store.minute_bars.upsert_frame(minute_frame("DDD", DAY2, [10_000] * 381, skip=set(range(50, 381))))
    bars, report = load_bars(store, ["AAA", "BBB", "CCC", "DDD"], [DAY1, DAY2], load_market(), 0.3)
    assert set(bars["symbol"]) == {"AAA", "DDD"}
    assert (report.no_prev_close, report.gap) == (1, 1)
    assert {(s, r) for s, _, r in report.dropped} == {("BBB", "no_prev_close"), ("CCC", "gap")}
    assert bars[bars["symbol"] == "DDD"]["filled"].sum() == 381 - 50


def test_daily_stats_uses_only_previous_days() -> None:
    days = pd.bdate_range("2026-01-05", periods=40).date
    rng = np.random.default_rng(0)
    close = 10_000 + np.cumsum(rng.integers(-200, 200, len(days)))
    daily = pd.DataFrame({"symbol": "AAA", "date": days, "open": close, "high": close + 100,
                          "low": close - 100, "close": close, "volume": 1, "value": 1})
    stats = daily_stats(daily, atr_window=14, ma_window=20)
    # 누출 검사: 마지막 날의 일봉을 크게 바꿔도 그날 값(전일까지)은 그대로다
    changed = daily.copy()
    changed.loc[changed.index[-1], ["high", "low", "close"]] = [99_999, 1, 50_000]
    assert stats.iloc[-1]["atr_rate"] == daily_stats(changed, 14, 20).iloc[-1]["atr_rate"]
    assert stats.iloc[-1]["ma_gap"] == daily_stats(changed, 14, 20).iloc[-1]["ma_gap"]
    # 값 확인: D 의 atr_rate = D-1 까지 14일 TR 평균 / D-1 종가
    prev = daily.iloc[:-1]
    tr = np.maximum.reduce([prev["high"] - prev["low"], (prev["high"] - prev["close"].shift()).abs(),
                            (prev["low"] - prev["close"].shift()).abs()])
    assert stats.iloc[-1]["atr_rate"] == pytest.approx(tr[-14:].mean() / prev["close"].iloc[-1])
    # 창이 다 차기 전(전일 TR 14개 미만)은 값이 없다
    assert stats["atr_rate"].iloc[:15].isna().all() and stats["atr_rate"].iloc[15:].notna().all()


def test_universe_pairs(store) -> None:
    members = pd.DataFrame({"symbol": ["AAA", "BBB"], "rank": [1, 2], "avg_value": [10, 5],
                            "last_close": [1000, 2000]})
    store.universe.replace_month(dt.date(2026, 3, 3), members)
    pairs = universe_pairs(store, include_preferred=True)
    assert set(map(tuple, pairs[["symbol", "year", "month"]].to_numpy())) == {("AAA", 2026, 3), ("BBB", 2026, 3)}


def test_settings_load() -> None:
    strategy = load_strategy()
    settings = load_train_settings()
    assert strategy.exits.force_close == dt.time(15, 15)
    assert strategy.exits.tighten_trail_atr <= strategy.exits.trail_atr
    assert settings.candidates.stride_minutes == 5
