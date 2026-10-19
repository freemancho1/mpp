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
    open_ns = to_epoch_ns(calendar.session_open(day))
    auction_ns = to_epoch_ns(calendar.closing_auction_start(day))
    n_bars = (auction_ns - open_ns) // _MIN_NS
    start = open_ns + np.arange(n_bars, dtype=np.int64) * _MIN_NS
    end = start + _MIN_NS

    t = ticks[(ticks["ts"] >= open_ns) & (ticks["ts"] < auction_ns)]
    idx = ((t["ts"].to_numpy() - open_ns) // _MIN_NS).astype(np.int64)
    price = t["price"].to_numpy(dtype=np.int64)
    qty = t["qty"].to_numpy(dtype=np.int64)
    side = t["side"].to_numpy()

    g = pd.DataFrame({"i": idx, "p": price, "q": qty, "v": price * qty,
                      "b": np.where(side > 0, qty, 0), "s": np.where(side < 0, qty, 0)})
    agg = g.groupby("i").agg(open=("p", "first"), high=("p", "max"), low=("p", "min"), close=("p", "last"),
                             volume=("q", "sum"), value=("v", "sum"), n_trades=("p", "size"),
                             buy_vol=("b", "sum"), sell_vol=("s", "sum"))
    bars = agg.reindex(np.arange(n_bars))
    bars["close"] = bars["close"].ffill()
    first_close = bars["close"].dropna()
    fill0 = float(first_close.iloc[0]) if len(first_close) else np.nan
    bars["close"] = bars["close"].fillna(fill0)
    for col in ("open", "high", "low"):
        bars[col] = bars[col].fillna(bars["close"])
    for col in ("volume", "value", "n_trades", "buy_vol", "sell_vol"):
        bars[col] = bars[col].fillna(0)

    # 호가: 끝 시각 이전 마지막 스냅샷
    bid_qty_cols = [c for c in book.columns if c.startswith("bid_qty_")]
    ask_qty_cols = [c for c in book.columns if c.startswith("ask_qty_")]
    bts = book["ts"].to_numpy(dtype=np.int64)
    pos = np.searchsorted(bts, end, side="left") - 1  # ts < end 인 마지막 행
    ok = pos >= 0
    safe = np.where(ok, pos, 0)
    bid1 = np.where(ok, book["bid_px_1"].to_numpy()[safe], np.nan)
    ask1 = np.where(ok, book["ask_px_1"].to_numpy()[safe], np.nan)
    bq = np.where(ok, book[bid_qty_cols].to_numpy().sum(axis=1)[safe], np.nan)
    aq = np.where(ok, book[ask_qty_cols].to_numpy().sum(axis=1)[safe], np.nan)

    out = pd.DataFrame({
        "symbol": symbol,
        "day": pd.Timestamp(day),
        "bar_idx": np.arange(n_bars, dtype=np.int64),
        "start_ts": start,
        "end_ts": end,
    })
    for col in ("open", "high", "low", "close", "volume", "value", "n_trades", "buy_vol", "sell_vol"):
        out[col] = bars[col].to_numpy()
    out["bid1"], out["ask1"], out["bid_qty"], out["ask_qty"] = bid1, ask1, bq, aq
    for col in ("open", "high", "low", "close", "volume", "value", "n_trades", "buy_vol", "sell_vol"):
        out[col] = out[col].astype(np.int64)
    return out[BAR_COLUMNS]


def daily_summary(ticks: pd.DataFrame, symbol: str, day: dt.date) -> dict[str, object]:
    """하루치 체결 요약 (시가·고가·저가·종가·거래량). 종가는 마지막 체결(종가 단일가).

    이 값은 장 마감 후에 확정되므로 다음 거래일 피처로만 쓴다.
    """
    p = ticks["price"].to_numpy()
    return {
        "symbol": symbol,
        "day": pd.Timestamp(day),
        "open": int(p[0]),
        "high": int(p.max()),
        "low": int(p.min()),
        "close": int(p[-1]),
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
