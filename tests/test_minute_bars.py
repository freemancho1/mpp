"""KIS 분봉 → 학습용 분봉 변환 테스트."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from mps.collect import kis_minute
from mps.collect import storage
from mps.common.calendar import TradingCalendar
from mps.common.timeutil import kst, to_epoch_ns
from mps.features.bars import BAR_COLUMNS
from mps.features.minute_bars import bars_from_minutes, load_minute_bars
from tests.test_kis_minute import DAY, DAY_ROWS

CAL = TradingCalendar.from_config()
SETTINGS = kis_minute.load_backfill_settings()


def _real_day() -> pd.DataFrame:
    return kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)


def _minutes(day: dt.date, rows: list[tuple[str, int, int]], symbol: str = "A00001") -> pd.DataFrame:
    """rows: (HH:MM, 가격, 거래량). OHLC 는 모두 가격, 누적 거래대금은 가격 × 거래량 누적."""
    out, acml = [], 0
    for hhmm, px, vol in rows:
        acml += px * vol
        t = dt.time(int(hhmm[:2]), int(hhmm[3:]))
        out.append({"ts": to_epoch_ns(kst(day, t)), "symbol": symbol, "open": px, "high": px, "low": px,
                    "close": px, "volume": vol, "acml_value": acml})
    return pd.DataFrame(out)


def test_real_fixture_gives_380_session_bars_and_auction_close() -> None:
    m = _real_day()
    bars, daily, dropped = bars_from_minutes(m, DAY, CAL)
    assert not dropped and list(bars.columns) == BAR_COLUMNS
    assert len(bars) == 380 and bars["bar_idx"].tolist() == list(range(380))
    last_session = m[m["ts"] < to_epoch_ns(kst(DAY, dt.time(15, 20)))].iloc[-1]
    assert bars["close"].iloc[-1] == last_session["close"]
    assert daily.iloc[0]["close"] == 211500  # 15:30 종가 단일가는 일봉 종가로만
    assert int(bars["volume"].sum()) + 1040941 == int(daily.iloc[0]["volume"])
    assert bars[["buy_vol", "bid1", "ask_qty"]].isna().all().all()
    # 거래대금 차분의 합 = 15:19 봉까지의 누적 거래대금
    assert int(bars["value"].sum()) == int(last_session["acml_value"])


def test_gap_minutes_filled_with_previous_close() -> None:
    m = _minutes(DAY, [("09:00", 1000, 10), ("09:03", 1010, 5), ("15:30", 1020, 7)])
    bars, daily, _ = bars_from_minutes(m, DAY, CAL)
    b = bars.set_index("bar_idx")
    assert b.loc[1:2, "close"].tolist() == [1000, 1000] and b.loc[1:2, "volume"].tolist() == [0, 0]
    assert b.loc[1:2, "value"].tolist() == [0, 0]
    assert b.loc[3, "value"] == 1010 * 5  # 누적 차분
    assert b.loc[379, "close"] == 1010
    assert daily.iloc[0][["open", "high", "low", "close", "volume"]].tolist() == [1000, 1020, 1000, 1020, 22]


def test_symbol_day_without_first_bar_is_dropped_not_backfilled() -> None:
    m = pd.concat([_minutes(DAY, [("09:01", 1000, 10)], "LATE01"), _minutes(DAY, [("09:00", 500, 1)], "OK0001")])
    bars, daily, dropped = bars_from_minutes(m, DAY, CAL)
    assert dropped == ["LATE01"] and set(bars["symbol"]) == {"OK0001"} and list(daily["symbol"]) == ["OK0001"]


def test_bar_does_not_depend_on_later_minutes() -> None:
    m = _minutes(DAY, [("09:00", 1000, 10), ("09:01", 1005, 3), ("09:02", 990, 4)])
    base, _, _ = bars_from_minutes(m, DAY, CAL)
    m2 = m.copy()
    m2.loc[2, ["open", "high", "low", "close"]] = 5000
    m2.loc[2, "acml_value"] += 10**9
    changed, _, _ = bars_from_minutes(m2, DAY, CAL)
    pd.testing.assert_frame_equal(base.iloc[:2], changed.iloc[:2])


def test_load_from_date_layout(tmp_path: Path) -> None:
    d2 = dt.date(2026, 10, 21)
    storage.append_date_part(_minutes(DAY, [("09:00", 1000, 10)], "A00001"), tmp_path, DAY)
    storage.append_date_part(pd.concat([_minutes(d2, [("09:00", 1100, 1)], "A00001"),
                                        _minutes(d2, [("09:00", 50, 1)], "B00002")]), tmp_path, d2)
    bars, daily, dropped = load_minute_bars(tmp_path, [DAY, d2], CAL)
    assert len(bars) == 3 * 380 and not dropped
    assert list(daily[["symbol", "day"]].itertuples(index=False, name=None)) == [
        ("A00001", pd.Timestamp(DAY)), ("A00001", pd.Timestamp(d2)), ("B00002", pd.Timestamp(d2))]
    only_b, _, _ = load_minute_bars(tmp_path, [DAY, d2], CAL, symbols=["B00002"])
    assert set(only_b["symbol"]) == {"B00002"}
    assert np.array_equal(only_b["bar_idx"].to_numpy(), np.arange(380))
