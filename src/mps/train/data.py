"""학습 데이터 읽기·점검: 분봉을 하루 고정 칸(slot)으로 맞추고, 전일까지 일봉 통계를 붙인다.

- 읽는 테이블: minute_bars, daily_bars, universe_members, instruments (저장소 클래스로만 읽는다. 쓰지 않는다)
- 다른 모듈과의 관계: 수집 모듈이 채운 테이블을 읽기만 한다. 결과는 features·labels 단계가 쓴다
- 하루 칸: 정규장 시작 ~ 종가 단일가 시작 전 1분마다 한 칸 + 장 종료(15:30) 종가 봉 한 칸 = 381칸
  - KIS 는 체결이 없던 분의 봉을 주지 않는다 (2026-12-09 실측: 381칸 다 찬 날은 절반 정도)
  - 빈 칸은 직전 종가로 시가=고가=저가=종가, 거래량 0 으로 채운다 (그 분에 실제로 알 수 있던 값만 쓴다)
- 거래일은 기준 종목 일봉이 있는 날로 정한다 (market.yaml 휴장일은 2026년만 있다)
- 하루 분봉 개수로 종목·날을 거르지 않는다. 개수는 장이 끝나야 알 수 있어 그것으로 고르면 미래 정보다
  (2026-12-09 실측: 300칸 미만인 날이 21%, 대부분 거래가 뜸한 종목. 체결 가능성은 백테스트 참여율 한도가 다룬다)
- 분봉 가격도 수정주가로 보인다 (호가단위에 맞지 않는 값이 있다, 2026-12-09 실측). 체결가는 라벨 단계에서 호가단위로 맞춘다
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mps.common.config import Market
from mps.common.timeutil import KST
from mps.store import Store

# 하루 칸 DataFrame 의 열
BAR_COLUMNS: tuple[str, ...] = ("symbol", "date", "slot", "ts", "open", "high", "low", "close", "volume",
                                "acml_value", "filled", "prev_close")


@dataclass
class DataReport:
    """점검 결과: 읽은 종목·날 수와 뺀 이유별 수."""

    pairs: int = 0                  # 분봉이 있던 종목·날
    kept: int = 0                   # 남긴 종목·날
    no_prev_close: int = 0          # 직전 거래일 분봉이 없어 상하한가·갭을 알 수 없음
    gap: int = 0                    # 시가가 전일 종가 대비 가격제한폭을 넘음 (분할·병합 등 의심)
    filled_share: float = 0.0       # 남긴 칸 중 채운 칸 비율
    dropped: list[tuple[str, dt.date, str]] = field(default_factory=list)


def session_slots(market: Market) -> list[dt.time]:
    """하루 칸의 시작 시각 목록 (KST 벽시계). 정규장 시작 ~ 동시호가 시작 전 1분 + 장 종료 시각."""
    slots: list[dt.time] = []
    current = dt.datetime.combine(dt.date(2000, 1, 1), market.session_open)
    auction = dt.datetime.combine(dt.date(2000, 1, 1), market.closing_auction_start)
    while current < auction:
        slots.append(current.time())
        current += dt.timedelta(minutes=1)
    # 동시호가 동안에는 봉이 없고 장 종료 시각에 종가 봉 하나가 온다
    slots.append(market.session_close)
    return slots


def slot_of(slots: list[dt.time], wall: dt.time) -> int:
    """벽시계 시각 wall 에 시작하는 칸 번호. 없으면 ValueError."""
    return slots.index(wall)


def trading_days(store: Store, calendar_symbol: str, start: dt.date, end: dt.date) -> list[dt.date]:
    """기준 종목 일봉이 있는 날 (start~end, 오름차순)."""
    return store.daily_bars.trading_days(calendar_symbol, start, end)


def load_bars(store: Store, symbols: list[str], days: list[dt.date], market: Market,
              price_limit_rate: float) -> tuple[pd.DataFrame, DataReport]:
    """days 의 분봉을 하루 고정 칸으로 맞춰 읽는다.

    입력: symbols, days (연속한 거래일, 오름차순. 첫날은 전일 종가 용도로만 쓰고 결과에서 뺀다),
          market (칸 시각), price_limit_rate (갭 점검)
    출력: (BAR_COLUMNS DataFrame — symbol·date·slot 순, DataReport)
          prev_close: 직전 거래일 마지막 칸 종가 (원, 상하한가 계산용)
    """
    report = DataReport()
    if len(days) < 2 or not symbols:
        return _empty_bars(), report
    slots = session_slots(market)
    slot_index = {wall: i for i, wall in enumerate(slots)}
    raw = store.minute_bars.read_frame(symbols, days[0], days[-1])
    if raw.empty:
        return _empty_bars(), report
    wall = raw["ts"].dt.tz_convert(KST)
    raw["date"] = wall.dt.date
    raw["slot"] = wall.dt.time.map(slot_index)
    # 칸 밖(장 전·시간외) 봉은 쓰지 않는다
    raw = raw[raw["slot"].notna() & raw["date"].isin(set(days))].copy()
    raw["slot"] = raw["slot"].astype(np.int64)

    counts = raw.groupby(["symbol", "date"]).size()
    # 첫날은 전일 종가 용도라 세지 않는다
    report.pairs = int((counts.index.get_level_values("date") != days[0]).sum())
    pairs = counts.index.to_frame(index=False)
    if pairs.empty:
        return _empty_bars(), report

    grid = _fill_grid(raw, pairs, len(slots))
    grid = _attach_prev_close(grid, days, report, price_limit_rate)
    grid = grid[grid["date"] != days[0]]
    if grid.empty:
        return _empty_bars(), report
    # 칸 시작 시각 = 그날 0시(KST) + 칸 벽시계 시각
    offsets = pd.to_timedelta([s.hour * 60 + s.minute for s in slots], unit="min")
    day_start = pd.to_datetime(grid["date"]).dt.tz_localize(KST)
    grid["ts"] = day_start + offsets[grid["slot"].to_numpy()]
    report.kept = int(grid[["symbol", "date"]].drop_duplicates().shape[0])
    report.filled_share = float(grid["filled"].mean())
    return grid[list(BAR_COLUMNS)].reset_index(drop=True), report


def _fill_grid(raw: pd.DataFrame, pairs: pd.DataFrame, n_slots: int) -> pd.DataFrame:
    """남길 (종목, 날) 마다 n_slots 칸을 만들고 빈 칸을 채운다."""
    repeated = pairs.loc[pairs.index.repeat(n_slots)].reset_index(drop=True)
    repeated["slot"] = np.tile(np.arange(n_slots, dtype=np.int64), len(pairs))
    grid = repeated.merge(raw.drop(columns=["ts"]), on=["symbol", "date", "slot"], how="left")
    grid["filled"] = grid["close"].isna()
    by_day = grid.groupby(["symbol", "date"], sort=False)
    # 빈 칸 종가 = 직전 칸 종가 (그때 알 수 있던 마지막 가격)
    close = by_day["close"].ffill()
    # 장 시작 직후 첫 체결 전 칸: 아직 가격이 없다. 첫 체결 봉의 시가로 채우되 거래량 0 이라 피처·체결에 쓰이지 않는다
    first_open = by_day["open"].transform("first")
    close = close.fillna(first_open)
    for column in ("open", "high", "low"):
        grid[column] = grid[column].fillna(close)
    grid["close"] = close
    grid["volume"] = grid["volume"].fillna(0)
    grid["acml_value"] = by_day["acml_value"].ffill().fillna(0)
    for column in ("open", "high", "low", "close", "volume", "acml_value"):
        grid[column] = grid[column].astype(np.int64)
    return grid.sort_values(["symbol", "date", "slot"]).reset_index(drop=True)


def _attach_prev_close(grid: pd.DataFrame, days: list[dt.date], report: DataReport,
                       price_limit_rate: float) -> pd.DataFrame:
    """직전 거래일 마지막 칸 종가를 붙이고, 그것이 없거나 시가 갭이 가격제한폭을 넘는 종목·날을 뺀다."""
    previous_day = {day: days[i - 1] for i, day in enumerate(days) if i > 0}
    day_table = grid.groupby(["symbol", "date"], sort=False).agg(day_open=("open", "first"),
                                                                 day_close=("close", "last")).reset_index()
    closes = day_table[["symbol", "date", "day_close"]].rename(columns={"date": "prev_date",
                                                                       "day_close": "prev_close"})
    day_table["prev_date"] = day_table["date"].map(previous_day)
    day_table = day_table.merge(closes, on=["symbol", "prev_date"], how="left")
    target = day_table["date"] != days[0]
    no_prev = target & day_table["prev_close"].isna()
    # 가격제한폭을 넘는 시가 갭은 실제로 나올 수 없다 → 분할·병합으로 가격 규모가 바뀐 날로 본다
    gap = target & ~no_prev & ((day_table["day_open"] / day_table["prev_close"] - 1).abs() > price_limit_rate)
    for reason, mask in (("no_prev_close", no_prev), ("gap", gap)):
        for row in day_table[mask].itertuples(index=False):
            report.dropped.append((row.symbol, row.date, reason))
    report.no_prev_close += int(no_prev.sum())
    report.gap += int(gap.sum())
    keep = day_table[~(no_prev | gap)][["symbol", "date", "prev_close"]]
    merged = grid.merge(keep, on=["symbol", "date"], how="inner")
    # 첫날(전일 종가 용도)은 prev_close 가 없어도 남겨 두었다가 load_bars 가 뺀다
    merged["prev_close"] = merged["prev_close"].fillna(0).astype(np.int64)
    return merged


def daily_stats(daily: pd.DataFrame, atr_window: int, ma_window: int) -> pd.DataFrame:
    """전일까지의 일봉으로 만든 일 단위 값. 출력 행의 date 날 장중에 쓸 수 있는 값이다.

    입력: daily (DAILY_COLUMNS, 수정주가), atr_window, ma_window (거래일 수)
    출력: symbol, date, atr_rate (일 ATR / 전일 종가, 비율), ma_gap (전일 종가 / 전일까지 이동평균 − 1)
          창이 다 차지 않은 날은 NaN
    비율로 두는 이유: 일봉(수정주가)과 분봉의 가격 규모가 달라도 분봉 가격에 곱해 쓸 수 있게
    """
    frame = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
    by_symbol = frame.groupby("symbol", sort=False)
    prev_close = by_symbol["close"].shift(1)
    true_range = pd.concat([frame["high"] - frame["low"], (frame["high"] - prev_close).abs(),
                            (frame["low"] - prev_close).abs()], axis=1).max(axis=1, skipna=False)
    # 첫 행은 전일 종가가 없어 TR 을 정할 수 없다
    true_range[prev_close.isna()] = np.nan
    atr = true_range.groupby(frame["symbol"]).transform(
        lambda s: s.rolling(atr_window, min_periods=atr_window).mean())
    ma = by_symbol["close"].transform(lambda s: s.rolling(ma_window, min_periods=ma_window).mean())
    frame["atr_rate"] = atr / frame["close"]
    frame["ma_gap"] = frame["close"] / ma - 1
    # 한 행 뒤로 민다: date 날 장중에는 전일까지의 값만 안다 (당일 일봉은 장이 끝나야 확정된다)
    for column in ("atr_rate", "ma_gap"):
        frame[column] = frame.groupby("symbol", sort=False)[column].shift(1)
    return frame[["symbol", "date", "atr_rate", "ma_gap"]]


def universe_pairs(store: Store, include_preferred: bool) -> pd.DataFrame:
    """월별 학습 종목군. 출력: symbol, year, month (그 달에 학습 표본으로 쓸 수 있는 종목).

    종목군은 그 달 첫 거래일 전날까지의 일봉으로 골랐으므로 그 달 표본을 거르는 데 써도 미래 정보가 아니다.
    """
    rows: list[pd.DataFrame] = []
    preferred = set() if include_preferred else store.instruments.preferred_symbols()
    for month_start in store.universe.months():
        members = store.universe.members(month_start)
        members = members[~members["symbol"].isin(preferred)]
        rows.append(pd.DataFrame({"symbol": members["symbol"], "year": month_start.year,
                                  "month": month_start.month}))
    if not rows:
        return pd.DataFrame(columns=["symbol", "year", "month"])
    return pd.concat(rows, ignore_index=True)


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(columns=list(BAR_COLUMNS))
