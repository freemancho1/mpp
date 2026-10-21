"""KIS REST 1분봉(raw/minute) → 학습용 분봉·일봉 요약.

- 분봉 꼴은 틱 집계 분봉(mps.features.bars.BAR_COLUMNS)과 같다. 체결 방향·호가 컬럼(buy_vol, sell_vol, bid1, ask1,
  bid_qty, ask_qty)은 KIS 분봉에 없어 NaN 이고, n_trades 는 0 이다
- bar_idx i 는 [장 시작 + i분, + (i+1)분) 구간 (KIS 분봉 ts = 봉 시작 시각). 접속매매 구간(09:00~15:20)만 쓴다
  - 15:30 종가 단일가 봉은 분봉에 넣지 않고 일봉 요약의 종가로만 쓴다 (틱 분봉과 같은 규칙)
- 빈 분(체결 없음)은 직전 종가로 OHLC 를 채우고 거래량·거래대금 0
- 첫 분봉(09:00)이 없는 종목·날짜는 뺀다. 뒤의 값으로 앞을 채우면 미래 정보가 들어가기 때문이다
- value(원) = KIS 누적 거래대금(acml_value)의 차분. 첫 분봉은 누적값 그대로 (시가 단일가 포함)
- 가격은 KIS 원 데이터(수정주가 아님). 날짜를 넘는 비교는 mps.features.adjust 로 기준 변경일을 거른다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from mps.collect import storage
from mps.common.calendar import TradingCalendar
from mps.common.timeutil import to_epoch_ns
from mps.features.bars import BAR_COLUMNS

_MIN_NS = 60 * 1_000_000_000
_NAN_COLUMNS = ("buy_vol", "sell_vol", "bid1", "ask1", "bid_qty", "ask_qty")
DAILY_SUMMARY_COLUMNS: list[str] = ["symbol", "day", "open", "high", "low", "close", "volume"]


def bars_from_minutes(minutes: pd.DataFrame, day: dt.date,
                      calendar: TradingCalendar) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """하루치 KIS 분봉(여러 종목)을 분봉·일봉 요약으로 바꾼다.

    입력: minutes (MINUTE_COLUMNS: ts 봉 시작 epoch ns, symbol, OHLC 원, volume 주, acml_value 원), day, calendar
    출력: (bars BAR_COLUMNS, daily DAILY_SUMMARY_COLUMNS, 첫 분봉이 없어 뺀 종목 목록)
    """
    open_ns = to_epoch_ns(calendar.session_open(day))
    auction_ns = to_epoch_ns(calendar.closing_auction_start(day))
    n_bars = int((auction_ns - open_ns) // _MIN_NS)
    bars_out, daily_out, dropped = [], [], []
    for symbol, g in minutes.groupby("symbol", sort=True):
        g = g.sort_values("ts", kind="stable")
        ts = g["ts"].to_numpy(np.int64)
        idx = (ts - open_ns) // _MIN_NS
        session = (ts >= open_ns) & (ts < auction_ns)
        if not (session & (idx == 0)).any():
            dropped.append(str(symbol))
            continue
        acml = g["acml_value"].to_numpy(np.int64)
        value = np.diff(acml, prepend=0)  # 같은 날 누적값의 차분 (첫 봉은 누적값 그대로)
        s = pd.DataFrame({"open": g["open"].to_numpy(), "high": g["high"].to_numpy(), "low": g["low"].to_numpy(),
                          "close": g["close"].to_numpy(), "volume": g["volume"].to_numpy(), "value": value},
                         index=idx)[session]
        s = s[~s.index.duplicated(keep="last")].reindex(np.arange(n_bars))
        s["close"] = s["close"].ffill()
        for col in ("open", "high", "low"):
            s[col] = s[col].fillna(s["close"])
        s[["volume", "value"]] = s[["volume", "value"]].fillna(0)

        start = open_ns + np.arange(n_bars, dtype=np.int64) * _MIN_NS
        b = pd.DataFrame({"symbol": str(symbol), "day": pd.Timestamp(day), "bar_idx": np.arange(n_bars, dtype=np.int64),
                          "start_ts": start, "end_ts": start + _MIN_NS})
        for col in ("open", "high", "low", "close", "volume", "value"):
            b[col] = s[col].to_numpy().astype(np.int64)
        b["n_trades"] = 0
        for col in _NAN_COLUMNS:
            b[col] = np.nan
        bars_out.append(b[BAR_COLUMNS])

        whole = g[ts >= open_ns]  # 시가 단일가 ~ 종가 단일가
        daily_out.append({"symbol": str(symbol), "day": pd.Timestamp(day), "open": int(whole["open"].iloc[0]),
                          "high": int(whole["high"].max()), "low": int(whole["low"].min()),
                          "close": int(whole["close"].iloc[-1]), "volume": int(whole["volume"].sum())})
    bars = pd.concat(bars_out, ignore_index=True) if bars_out else pd.DataFrame(columns=BAR_COLUMNS)
    return bars, pd.DataFrame(daily_out, columns=DAILY_SUMMARY_COLUMNS), dropped


def load_minute_bars(base_dir: Path, days: Iterable[dt.date], calendar: TradingCalendar,
                     symbols: Sequence[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict[dt.date, list[str]]]:
    """raw/minute 의 여러 날짜를 읽어 분봉·일봉 요약을 만든다.

    입력: base_dir (raw/minute), days, calendar, symbols (None 이면 그날 있는 모든 종목)
    출력: (bars, daily, 날짜별로 첫 분봉이 없어 뺀 종목). bars 는 종목·날짜·bar_idx 순
    """
    bars_list, daily_list, dropped = [], [], {}
    for day in days:
        m = storage.read_date(base_dir, day, list(symbols) if symbols else None)
        if m.empty:
            continue
        b, d, drop = bars_from_minutes(m, day, calendar)
        bars_list.append(b)
        daily_list.append(d)
        if drop:
            dropped[day] = drop
    if not bars_list:
        return pd.DataFrame(columns=BAR_COLUMNS), pd.DataFrame(columns=DAILY_SUMMARY_COLUMNS), dropped
    bars = pd.concat(bars_list, ignore_index=True).sort_values(["symbol", "day", "bar_idx"], kind="stable")
    daily = pd.concat(daily_list, ignore_index=True).sort_values(["symbol", "day"], kind="stable")
    return bars.reset_index(drop=True), daily.reset_index(drop=True), dropped
