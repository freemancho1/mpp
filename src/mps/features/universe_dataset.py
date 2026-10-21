"""학습 종목군(월별 거래대금 상위) KIS 분봉 → 진입 모델 학습 표본.

- 표본 시점: 셋업 대신 entry_start ~ entry_end 사이 분봉 끝마다 sample_every_minutes 간격 (모든 종목 같은 시각)
- 대상: 그 날이 속한 달의 학습 종목군에 든 종목만 (universe/<스냅숏>/monthly.csv, 시점 기준 구성)
- 피처: compute_features 재사용. 체결 방향·호가 피처는 KIS 분봉에 없어 입력에서 뺀다 (minute_feature_columns)
- 시장 맥락 (같은 분봉 끝까지 알 수 있는 값만)
  - mkt_ret_from_open: 그 달 종목군의 당일 시가 대비 로그수익률 평균
  - mkt_up_ratio: 그 달 종목군 중 당일 시가보다 오른 종목 비율
  - idx_ret_from_open: 시장 맥락 종목(069500) 당일 시가 대비 로그수익률
- 라벨: label_events 재사용 (다음 분봉 시가 진입, 기준 청산 정책, 장 마감 청산, 비용 후, 승리 > min_win_return)
- 체결 가능성: 진입 분봉 거래량 × max_participation_rate 가 기준 주문 수량보다 작으면 뺀다
  (기준 수량 = 운용자금 × 종목 비중 상한 ÷ 진입가)
- 가격 기준 변경일(분할 등) 이후 일봉 통계 창 동안은 전일 기반 피처를 가린다 (mps.features.adjust)
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, RiskLimits, Strategy
from mps.features.adjust import affected_rows, basis_breaks, mask_prev_day_features
from mps.features.dataset import n_bars_per_day
from mps.features.features import compute_features, feature_columns
from mps.features.labels import label_events

log = logging.getLogger(__name__)

# KIS 분봉에 없는 체결 방향·호가로 만드는 피처 (이름 접두어)
_TICK_ONLY_PREFIXES: tuple[str, ...] = ("flow_", "book_", "spread_")
MARKET_COLUMNS: list[str] = ["mkt_ret_from_open", "mkt_up_ratio", "idx_ret_from_open"]
SAMPLE_SETUP = "grid"


def minute_feature_columns(strategy: Strategy) -> list[str]:
    """분봉 모델 입력 컬럼 = 분봉으로 만들 수 있는 피처 + 시장 맥락 (순서 고정)."""
    base = [c for c in feature_columns(strategy.features) if not c.startswith(_TICK_ONLY_PREFIXES)]
    return base + MARKET_COLUMNS


def membership(monthly: pd.DataFrame, days: Sequence[dt.date]) -> pd.DataFrame:
    """날짜별 학습 종목군. monthly(month, symbol) 에서 각 날짜 이전(같은 날 포함) 마지막 month 의 구성을 쓴다.

    출력: symbol, day(Timestamp). 첫 month 이전 날짜는 빠진다
    """
    m = monthly.assign(month=pd.to_datetime(monthly["month"]))
    months = np.sort(m["month"].unique())
    d = pd.to_datetime(pd.Series(list(days)))
    pos = np.searchsorted(months, d.to_numpy(), side="right") - 1
    pairs = pd.DataFrame({"day": d, "month": np.where(pos >= 0, months[np.clip(pos, 0, None)], np.datetime64("NaT"))})
    pairs = pairs.dropna()
    out = pairs.merge(m[["month", "symbol"]], on="month")[["symbol", "day"]]
    return out.astype({"symbol": str}).sort_values(["day", "symbol"], kind="stable").reset_index(drop=True)


def market_context(bars: pd.DataFrame, members: pd.DataFrame, index_symbol: str | None) -> pd.DataFrame:
    """(day, bar_idx) 별 시장 맥락. 같은 분봉의 종가와 당일 시가만 쓴다.

    입력: bars (BAR_COLUMNS, 여러 종목), members (symbol, day), index_symbol (없으면 idx_ret_from_open 은 NaN)
    출력: day, bar_idx + MARKET_COLUMNS
    """
    b = bars[["symbol", "day", "bar_idx", "open", "close"]].assign(day=lambda x: pd.to_datetime(x["day"]))
    day_open = b.groupby(["symbol", "day"], sort=False)["open"].transform("first").astype(float)
    b = b.assign(r=np.log(b["close"].astype(float) / day_open))
    mem = b.merge(members.assign(day=pd.to_datetime(members["day"])), on=["symbol", "day"], how="inner")
    agg = mem.groupby(["day", "bar_idx"], sort=True).agg(mkt_ret_from_open=("r", "mean"),
                                                          mkt_up_ratio=("r", lambda x: float((x > 0).mean())))
    agg = agg.reset_index()
    if index_symbol is not None:
        idx = b[b["symbol"] == index_symbol][["day", "bar_idx", "r"]].rename(columns={"r": "idx_ret_from_open"})
        agg = agg.merge(idx, on=["day", "bar_idx"], how="left")
    else:
        agg["idx_ret_from_open"] = np.nan
    return agg[["day", "bar_idx", *MARKET_COLUMNS]]


def sample_rows(features: pd.DataFrame, strategy: Strategy, calendar: TradingCalendar, every: int,
                allowed: pd.DataFrame) -> pd.DataFrame:
    """표본 시점(EVENT_COLUMNS). 분봉 끝 시각이 entry_start~entry_end 이고 (bar_idx+1) 이 every 의 배수인 행.

    allowed (symbol, day) 에 든 종목·날짜만.
    """
    sp = strategy.setups
    open_min = calendar.market.session_open.hour * 60 + calendar.market.session_open.minute
    end_min = open_min + features["bar_idx"].to_numpy() + 1
    lo = sp.entry_start.hour * 60 + sp.entry_start.minute
    hi = sp.entry_end.hour * 60 + sp.entry_end.minute
    pick = (end_min >= lo) & (end_min <= hi) & ((features["bar_idx"].to_numpy() + 1) % every == 0)
    ev = features.loc[pick, ["symbol", "day", "bar_idx", "end_ts"]].assign(row=np.flatnonzero(pick))
    ev = ev.merge(allowed.assign(day=pd.to_datetime(allowed["day"])), on=["symbol", "day"], how="inner")
    ev["setup"] = SAMPLE_SETUP
    return ev[["row", "symbol", "day", "bar_idx", "end_ts", "setup"]].sort_values("row").reset_index(drop=True)


@dataclass
class BuildReport:
    """데이터셋 만들기 요약."""

    symbols: int = 0
    samples: int = 0
    labeled: int = 0
    censored: int = 0
    illiquid: int = 0
    basis_breaks: list[tuple[str, str, float]] = field(default_factory=list)


def build_symbol_dataset(bars: pd.DataFrame, daily: pd.DataFrame, context: pd.DataFrame, allowed: pd.DataFrame,
                         affected: pd.DataFrame, strategy: Strategy, costs: Costs, limits: RiskLimits,
                         calendar: TradingCalendar, every: int) -> tuple[pd.DataFrame, int, int, int]:
    """한 종목의 표본 데이터셋.

    입력: bars·daily (그 종목의 분봉과 분봉 일봉 요약), context (market_context 출력), allowed (그 종목이 종목군에 든 날),
          affected (전일 기반 피처를 가릴 종목·날짜), every (표본 간격, 분)
    출력: (표본 = 이벤트 + 라벨 + minute_feature_columns, 표본 수, 미완료 수, 체결 불가로 뺀 수)
    """
    f = compute_features(bars, daily, strategy.features, n_bars_per_day(calendar))
    f = mask_prev_day_features(f, affected)
    f = f.merge(context, on=["day", "bar_idx"], how="left") if len(context) else f.assign(
        **{c: np.nan for c in MARKET_COLUMNS})
    ev = sample_rows(f, strategy, calendar, every, allowed)
    if ev.empty:
        return pd.DataFrame(), 0, 0, 0
    lab = label_events(f, ev, strategy.exits, costs, calendar, strategy.entry.min_win_return)
    n_censored = int(lab.attrs.get("n_censored", 0))
    if lab.empty:
        return pd.DataFrame(), len(ev), n_censored, 0
    vol = f["volume"].to_numpy(float)[lab["entry_row"].to_numpy()]
    ref_qty = limits.trading_capital * limits.max_weight_per_symbol / lab["entry_price"].to_numpy(float)
    ok = vol * costs.max_participation_rate >= ref_qty
    lab = lab[ok].reset_index(drop=True)
    cols = minute_feature_columns(strategy)
    feats = f.iloc[lab["row"].to_numpy()][cols].reset_index(drop=True)
    return pd.concat([lab, feats], axis=1), len(ev), n_censored, int((~ok).sum())


def build_universe_dataset(bars: pd.DataFrame, minute_daily: pd.DataFrame, adj_daily: pd.DataFrame,
                           monthly: pd.DataFrame, strategy: Strategy, costs: Costs, limits: RiskLimits,
                           calendar: TradingCalendar, every: int, index_symbol: str | None,
                           basis_tolerance: float) -> tuple[pd.DataFrame, BuildReport]:
    """모든 종목의 표본 데이터셋. 결정 시각(end_ts) 오름차순.

    입력: bars·minute_daily (load_minute_bars 출력), adj_daily (snapshot_daily_close 출력), monthly (종목군),
          every (표본 간격, 분), index_symbol (시장 맥락 종목), basis_tolerance (기준 변경 판정 허용치)
    """
    rep = BuildReport()
    days = sorted(pd.to_datetime(bars["day"]).dt.date.unique())
    members = membership(monthly, days)
    context = market_context(bars, members, index_symbol)
    breaks = basis_breaks(minute_daily, adj_daily, basis_tolerance)
    rep.basis_breaks = [(r.symbol, str(pd.Timestamp(r.day).date()), float(r.ratio_change))
                        for r in breaks.itertuples(index=False)]
    window = max(strategy.features.daily_atr_window, strategy.features.daily_ma_window)
    affected = affected_rows(breaks, minute_daily, window)

    out = []
    bars_by = dict(tuple(bars.groupby("symbol", sort=True)))
    daily_by = dict(tuple(minute_daily.groupby("symbol", sort=True)))
    members_by = dict(tuple(members.groupby("symbol", sort=True)))
    for symbol, allowed in members_by.items():
        if symbol not in bars_by:
            continue
        ds, n, cens, illiq = build_symbol_dataset(
            bars_by[symbol].reset_index(drop=True), daily_by[symbol], context, allowed,
            affected[affected["symbol"] == symbol], strategy, costs, limits, calendar, every)
        rep.symbols += 1
        rep.samples += n
        rep.censored += cens
        rep.illiquid += illiq
        if len(ds):
            out.append(ds)
    data = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(data):
        data = data.sort_values(["end_ts", "symbol"], kind="stable").reset_index(drop=True)
    rep.labeled = len(data)
    return data, rep
