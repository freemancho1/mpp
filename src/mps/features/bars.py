"""체결·호가 → 1분봉 집계.

- 분봉 i 는 [장 시작 + i분, 장 시작 + (i+1)분) 구간이며, 그 끝 시각(end_ts)에 확정된다
- 분봉에는 끝 시각 이전(ts < end_ts)의 체결·호가만 들어간다
- 09:00:00 시가 단일가 체결은 첫 분봉에 들어가고, 15:30 종가 단일가 체결은 분봉에 넣지 않는다
  (종가는 일봉 요약에만 쓰이며, 다음 거래일부터 피처로 쓸 수 있다)
- 체결이 없는 분봉은 직전 종가로 OHLC 를 채우고 거래량 0 으로 둔다
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.timeutil import to_epoch_ns

_MIN_NS = 60 * 1_000_000_000

BAR_COLUMNS: list[str] = [
    "symbol", "day", "bar_idx", "start_ts", "end_ts",
    "open", "high", "low", "close", "volume", "value", "n_trades",
    "buy_vol", "sell_vol", "bid1", "ask1", "bid_qty", "ask_qty",
]


def build_bars(
    ticks: pd.DataFrame,
    book: pd.DataFrame,
    symbol: str,
    day: dt.date,
    calendar: TradingCalendar,
) -> pd.DataFrame:
    """하루치 체결·호가로 접속매매 구간 1분봉을 만든다.

    입력: ticks, book (mps.collect.schema 형식), symbol, day, calendar
    출력: BAR_COLUMNS DataFrame (분봉 수 = 접속매매 분 수). 가격 원, 수량 주, value 원, ts epoch ns
      bid1/ask1/bid_qty/ask_qty 는 끝 시각 이전 마지막 호가 스냅샷 (10단계 잔량 합). 없으면 NaN
    """
    # 접속매매 구간 [09:00, 15:20) 을 1분 칸으로 나눈다
    open_ns = to_epoch_ns(calendar.session_open(day))
    auction_ns = to_epoch_ns(calendar.closing_auction_start(day))
    n_bars = (auction_ns - open_ns) // _MIN_NS
    start = open_ns + np.arange(n_bars, dtype=np.int64) * _MIN_NS
    end = start + _MIN_NS

    # 접속매매 구간 체결만 (09:00:00 시가 단일가는 포함, 15:30 종가 단일가는 제외)
    session_ticks = ticks[(ticks["ts"] >= open_ns) & (ticks["ts"] < auction_ns)]
    bar_index = ((session_ticks["ts"].to_numpy() - open_ns) // _MIN_NS).astype(np.int64)
    price = session_ticks["price"].to_numpy(dtype=np.int64)
    qty = session_ticks["qty"].to_numpy(dtype=np.int64)
    side = session_ticks["side"].to_numpy()

    # 체결 하나하나를 칸별로 모은다: OHLC, 거래량, 거래대금, 체결 수, 매수·매도 주도 체결량
    trades = pd.DataFrame({"bar": bar_index, "price": price, "qty": qty, "value": price * qty,
                           "buy_qty": np.where(side > 0, qty, 0), "sell_qty": np.where(side < 0, qty, 0)})
    per_bar = trades.groupby("bar").agg(open=("price", "first"), high=("price", "max"), low=("price", "min"),
                                        close=("price", "last"), volume=("qty", "sum"), value=("value", "sum"),
                                        n_trades=("price", "size"), buy_vol=("buy_qty", "sum"),
                                        sell_vol=("sell_qty", "sum"))
    bars = per_bar.reindex(np.arange(n_bars))
    # 빈 분: 직전 종가로 채운다
    bars["close"] = bars["close"].ffill()
    # 장 초반 첫 체결 전 칸은 채울 직전 값이 없어 첫 종가로 채운다
    # (주의: 뒤의 값으로 앞을 채우는 것이라 엄밀히는 미래 정보다. 가상 데이터는 09:00 시가 체결이 항상 있어
    #  실제로는 쓰이지 않는다. KIS 분봉 로더(minute_bars)는 이런 종목·날짜를 빼는 쪽을 택했다)
    first_close = bars["close"].dropna()
    first_close_value = float(first_close.iloc[0]) if len(first_close) else np.nan
    bars["close"] = bars["close"].fillna(first_close_value)
    for column in ("open", "high", "low"):
        bars[column] = bars[column].fillna(bars["close"])
    for column in ("volume", "value", "n_trades", "buy_vol", "sell_vol"):
        bars[column] = bars[column].fillna(0)

    # 호가: 각 칸 끝 시각 "이전"의 마지막 스냅샷 (끝 시각 정각 스냅샷은 다음 칸 정보라 쓰지 않는다)
    bid_qty_columns = [column for column in book.columns if column.startswith("bid_qty_")]
    ask_qty_columns = [column for column in book.columns if column.startswith("ask_qty_")]
    book_ts = book["ts"].to_numpy(dtype=np.int64)
    snapshot_position = np.searchsorted(book_ts, end, side="left") - 1  # ts < end 인 마지막 행
    has_snapshot = snapshot_position >= 0
    safe_position = np.where(has_snapshot, snapshot_position, 0)
    bid1 = np.where(has_snapshot, book["bid_px_1"].to_numpy()[safe_position], np.nan)
    ask1 = np.where(has_snapshot, book["ask_px_1"].to_numpy()[safe_position], np.nan)
    # 10단계 잔량 합
    bid_qty_total = np.where(has_snapshot, book[bid_qty_columns].to_numpy().sum(axis=1)[safe_position], np.nan)
    ask_qty_total = np.where(has_snapshot, book[ask_qty_columns].to_numpy().sum(axis=1)[safe_position], np.nan)

    out = pd.DataFrame({
        "symbol": symbol,
        "day": pd.Timestamp(day),
        "bar_idx": np.arange(n_bars, dtype=np.int64),
        "start_ts": start,
        "end_ts": end,
    })
    for column in ("open", "high", "low", "close", "volume", "value", "n_trades", "buy_vol", "sell_vol"):
        out[column] = bars[column].to_numpy()
    out["bid1"], out["ask1"], out["bid_qty"], out["ask_qty"] = bid1, ask1, bid_qty_total, ask_qty_total
    for column in ("open", "high", "low", "close", "volume", "value", "n_trades", "buy_vol", "sell_vol"):
        out[column] = out[column].astype(np.int64)
    return out[BAR_COLUMNS]


def daily_summary(ticks: pd.DataFrame, symbol: str, day: dt.date) -> dict[str, object]:
    """하루치 체결 요약 (시가·고가·저가·종가·거래량). 종가는 마지막 체결(종가 단일가).

    이 값은 장 마감 후에 확정되므로 다음 거래일 피처로만 쓴다.
    """
    prices = ticks["price"].to_numpy()
    return {
        "symbol": symbol,
        "day": pd.Timestamp(day),
        "open": int(prices[0]),
        "high": int(prices.max()),
        "low": int(prices.min()),
        "close": int(prices[-1]),   # 마지막 체결 = 15:30 종가 단일가
        "volume": int(ticks["qty"].sum()),
    }


def build_bar_dataset(
    tick_dir: Path,
    book_dir: Path,
    out_dir: Path,
    symbol: str,
    calendar: TradingCalendar,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """raw 저장소의 모든 일자를 분봉·일봉으로 만들어 out_dir/<symbol>/ 에 저장하고 반환한다.

    출력 파일: out_dir/<symbol>/bars.parquet, out_dir/<symbol>/daily.parquet (raw 에서 다시 만들 수 있는 파생 데이터)
    """
    from mps.collect.storage import list_days, read_day

    bars_list, daily_rows = [], []
    for day in list_days(tick_dir, symbol):
        ticks = read_day(tick_dir, symbol, day)
        book = read_day(book_dir, symbol, day)
        bars_list.append(build_bars(ticks, book, symbol, day, calendar))
        daily_rows.append(daily_summary(ticks, symbol, day))
    if not bars_list:
        raise FileNotFoundError(f"raw 데이터가 없습니다: {tick_dir / symbol}")
    bars = pd.concat(bars_list, ignore_index=True)
    daily = pd.DataFrame(daily_rows)
    folder = out_dir / symbol
    folder.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(folder / "bars.parquet", index=False)
    daily.to_parquet(folder / "daily.parquet", index=False)
    return bars, daily
