"""학습 종목군(월별 거래대금 상위) KIS 분봉 → 진입 모델 학습 표본.

- 표본 시점: 셋업 대신 entry_start ~ entry_end 사이 분봉 끝마다 sample_every_minutes 간격 (모든 종목 같은 시각)
- 대상: 그 날이 속한 달의 학습 종목군에 든 종목만 (universe/<스냅숏>/monthly.csv, 시점 기준 구성)
- 피처: compute_features 재사용. 체결 방향·호가 피처는 KIS 분봉에 없어 입력에서 뺀다 (minute_feature_columns)
- 시장 맥락 (같은 분봉 끝까지 알 수 있는 값만)
  - mkt_ret_from_open: 그 달 종목군의 당일 시가 대비 로그수익률 평균
  - mkt_up_ratio: 그 달 종목군 중 당일 시가보다 오른 종목 비율
  - idx_ret_from_open: 시장 맥락 종목(069500) 당일 시가 대비 로그수익률
- 라벨: label_events 재사용 (다음 분봉 시가 진입, 기준 청산 정책, 장 마감 청산, 비용 후, 승리 > min_win_return)
- 체결 가능성: 결정 분봉 거래량 × max_participation_rate 가 기준 주문 수량보다 작으면 뺀다 (결정 때 아는 값)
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
    # 체결 방향·호가가 필요한 피처(flow_*, book_*, spread_*)는 KIS 분봉으로 만들 수 없어 뺀다
    minute_only = [column for column in feature_columns(strategy.features)
                   if not column.startswith(_TICK_ONLY_PREFIXES)]
    return minute_only + MARKET_COLUMNS


def membership(monthly: pd.DataFrame, days: Sequence[dt.date]) -> pd.DataFrame:
    """날짜별 학습 종목군. monthly(month, symbol) 에서 각 날짜 이전(같은 날 포함) 마지막 month 의 구성을 쓴다.

    출력: symbol, day(Timestamp). 첫 month 이전 날짜는 빠진다
    """
    monthly = monthly.assign(month=pd.to_datetime(monthly["month"]))
    months = np.sort(monthly["month"].unique())
    day_series = pd.to_datetime(pd.Series(list(days)))
    # 각 날짜보다 늦지 않은 마지막 달 (같은 날 포함): 4월 1일 구성은 4월 1일부터 쓴다
    month_position = np.searchsorted(months, day_series.to_numpy(), side="right") - 1
    month_of_day = np.where(month_position >= 0, months[np.clip(month_position, 0, None)], np.datetime64("NaT"))
    # 첫 달보다 이른 날은 구성이 없으므로 뺀다
    day_month = pd.DataFrame({"day": day_series, "month": month_of_day}).dropna()
    members = day_month.merge(monthly[["month", "symbol"]], on="month")[["symbol", "day"]]
    return members.astype({"symbol": str}).sort_values(["day", "symbol"], kind="stable").reset_index(drop=True)


def market_context(bars: pd.DataFrame, members: pd.DataFrame, index_symbol: str | None) -> pd.DataFrame:
    """(day, bar_idx) 별 시장 맥락. 같은 분봉의 종가와 당일 시가만 쓴다.

    입력: bars (BAR_COLUMNS, 여러 종목), members (symbol, day), index_symbol (없으면 idx_ret_from_open 은 NaN)
    출력: day, bar_idx + MARKET_COLUMNS
    """
    prices = bars[["symbol", "day", "bar_idx", "open", "close"]].assign(day=lambda frame: pd.to_datetime(frame["day"]))
    # 종목마다 당일 시가 대비 지금(이 분봉 종가) 로그수익률 → 이 분봉 끝에 아는 값만 쓴다
    day_open = prices.groupby(["symbol", "day"], sort=False)["open"].transform("first").astype(float)
    prices = prices.assign(ret_from_open=np.log(prices["close"].astype(float) / day_open))
    # 그날 종목군에 든 종목만 평균에 넣는다 (시점 기준 구성)
    members = members.assign(day=pd.to_datetime(members["day"]))
    member_prices = prices.merge(members, on=["symbol", "day"], how="inner")
    context = member_prices.groupby(["day", "bar_idx"], sort=True).agg(
        mkt_ret_from_open=("ret_from_open", "mean"),                                   # 종목군 평균 수익률
        mkt_up_ratio=("ret_from_open", lambda values: float((values > 0).mean())),     # 오른 종목 비율
    ).reset_index()
    if index_symbol is not None:
        # 시장 맥락 종목(KODEX 200)의 당일 수익률
        index_ret = (prices[prices["symbol"] == index_symbol][["day", "bar_idx", "ret_from_open"]]
                     .rename(columns={"ret_from_open": "idx_ret_from_open"}))
        context = context.merge(index_ret, on=["day", "bar_idx"], how="left")
    else:
        context["idx_ret_from_open"] = np.nan
    return context[["day", "bar_idx", *MARKET_COLUMNS]]


def sample_rows(features: pd.DataFrame, strategy: Strategy, calendar: TradingCalendar, every: int,
                allowed: pd.DataFrame) -> pd.DataFrame:
    """표본 시점(EVENT_COLUMNS). 분봉 끝 시각이 entry_start~entry_end 이고 (bar_idx+1) 이 every 의 배수인 행.

    allowed (symbol, day) 에 든 종목·날짜만.
    """
    setup_params = strategy.setups
    # 분봉 끝 시각을 "자정부터 몇 분"으로 바꿔 진입 시간대와 비교한다
    session_open_minute = calendar.market.session_open.hour * 60 + calendar.market.session_open.minute
    bar_end_minute = session_open_minute + features["bar_idx"].to_numpy() + 1
    first_minute = setup_params.entry_start.hour * 60 + setup_params.entry_start.minute
    last_minute = setup_params.entry_end.hour * 60 + setup_params.entry_end.minute
    # 진입 시간대 안 + every 분 간격 (매분 표본은 서로 거의 겹쳐 학습에 도움이 적다)
    is_sample = ((bar_end_minute >= first_minute) & (bar_end_minute <= last_minute)
                 & ((features["bar_idx"].to_numpy() + 1) % every == 0))
    events = features.loc[is_sample, ["symbol", "day", "bar_idx", "end_ts"]].assign(row=np.flatnonzero(is_sample))
    # 그 종목이 그날 학습 종목군에 든 경우만 남긴다
    events = events.merge(allowed.assign(day=pd.to_datetime(allowed["day"])), on=["symbol", "day"], how="inner")
    events["setup"] = SAMPLE_SETUP
    return events[["row", "symbol", "day", "bar_idx", "end_ts", "setup"]].sort_values("row").reset_index(drop=True)


@dataclass
class BuildReport:
    """데이터셋 만들기 요약."""

    symbols: int = 0     # 처리한 종목 수
    samples: int = 0     # 표본 시점 수 (라벨 전)
    labeled: int = 0     # 라벨까지 붙은 표본 수
    censored: int = 0    # 데이터 끝까지 청산되지 않아 뺀 수
    illiquid: int = 0    # 거래량이 기준 주문보다 작아 뺀 수
    basis_breaks: list[tuple[str, str, float]] = field(default_factory=list)   # (종목, 날짜, 비율 변화)


def build_symbol_dataset(bars: pd.DataFrame, daily: pd.DataFrame, context: pd.DataFrame, allowed: pd.DataFrame,
                         affected: pd.DataFrame, strategy: Strategy, costs: Costs, limits: RiskLimits,
                         calendar: TradingCalendar, every: int) -> tuple[pd.DataFrame, int, int, int]:
    """한 종목의 표본 데이터셋.

    입력: bars·daily (그 종목의 분봉과 분봉 일봉 요약), context (market_context 출력), allowed (그 종목이 종목군에 든 날),
          affected (전일 기반 피처를 가릴 종목·날짜), every (표본 간격, 분)
    출력: (표본 = 이벤트 + 라벨 + minute_feature_columns, 표본 수, 미완료 수, 체결 불가로 뺀 수)
    """
    # 1) 피처 (같은 종목의 모든 날 분봉으로 계산. 장중 창은 날마다 새로 시작)
    features = compute_features(bars, daily, strategy.features, n_bars_per_day(calendar))
    # 2) 분할·병합 직후 기간은 전일 기반 피처를 가린다 (두 가격 기준이 섞이지 않게)
    features = mask_prev_day_features(features, affected)
    # 3) 시장 맥락을 같은 (날짜, 분봉) 에 붙인다. left merge 는 행 순서를 지킨다 (row 번호가 그대로 유효)
    if len(context):
        features = features.merge(context, on=["day", "bar_idx"], how="left")
    else:
        features = features.assign(**{column: np.nan for column in MARKET_COLUMNS})
    # 4) 표본 시점 고르기
    events = sample_rows(features, strategy, calendar, every, allowed)
    if events.empty:
        return pd.DataFrame(), 0, 0, 0
    # 5) 라벨: 다음 분봉 시가 진입 → 기준 청산 정책 → 비용 후 수익률
    labels = label_events(features, events, strategy.exits, costs, calendar, strategy.entry.min_win_return)
    n_censored = int(labels.attrs.get("n_censored", 0))
    if labels.empty:
        return pd.DataFrame(), len(events), n_censored, 0
    # 6) 체결 가능성: 결정 분봉 거래량 × 참여율 상한 ≥ 기준 주문 수량 인 표본만 남긴다
    #    결정 시점에 아는 "결정 분봉" 거래량을 쓴다. 진입 분봉 거래량은 결정 때 모르는 값이라
    #    그것으로 표본을 고르면 실전에서 할 수 없는 선택이 학습에 들어간다 (2026-10-22 검토에서 고침)
    decision_volume = features["volume"].to_numpy(float)[labels["row"].to_numpy()]
    reference_qty = limits.trading_capital * limits.max_weight_per_symbol / labels["entry_price"].to_numpy(float)
    executable = decision_volume * costs.max_participation_rate >= reference_qty
    labels = labels[executable].reset_index(drop=True)
    # 7) 결정 분봉의 피처만 붙인다 (라벨 구간의 피처는 들어가지 않는다)
    model_features = features.iloc[labels["row"].to_numpy()][minute_feature_columns(strategy)].reset_index(drop=True)
    return pd.concat([labels, model_features], axis=1), len(events), n_censored, int((~executable).sum())


def build_universe_dataset(bars: pd.DataFrame, minute_daily: pd.DataFrame, adj_daily: pd.DataFrame,
                           monthly: pd.DataFrame, strategy: Strategy, costs: Costs, limits: RiskLimits,
                           calendar: TradingCalendar, every: int, index_symbol: str | None,
                           basis_tolerance: float) -> tuple[pd.DataFrame, BuildReport]:
    """모든 종목의 표본 데이터셋. 결정 시각(end_ts) 오름차순.

    입력: bars·minute_daily (load_minute_bars 출력), adj_daily (snapshot_daily_close 출력), monthly (종목군),
          every (표본 간격, 분), index_symbol (시장 맥락 종목), basis_tolerance (기준 변경 판정 허용치)
    """
    report = BuildReport()
    days = sorted(pd.to_datetime(bars["day"]).dt.date.unique())
    # 날짜별 종목군과 (날짜, 분봉) 별 시장 맥락은 모든 종목이 같이 쓴다
    members = membership(monthly, days)
    context = market_context(bars, members, index_symbol)
    # 분할·병합 같은 가격 기준 변경일과, 그 뒤 일봉 통계 창 동안 가릴 (종목, 날짜)
    breaks = basis_breaks(minute_daily, adj_daily, basis_tolerance)
    report.basis_breaks = [(row.symbol, str(pd.Timestamp(row.day).date()), float(row.ratio_change))
                           for row in breaks.itertuples(index=False)]
    window = max(strategy.features.daily_atr_window, strategy.features.daily_ma_window)
    affected = affected_rows(breaks, minute_daily, window)

    symbol_datasets = []
    bars_by_symbol = dict(tuple(bars.groupby("symbol", sort=True)))
    daily_by_symbol = dict(tuple(minute_daily.groupby("symbol", sort=True)))
    members_by_symbol = dict(tuple(members.groupby("symbol", sort=True)))
    # 종목군에 한 번이라도 든 종목만, 하나씩 (메모리를 아끼고 종목 사이 섞임을 막는다)
    for symbol, allowed in members_by_symbol.items():
        if symbol not in bars_by_symbol:
            continue
        dataset, n_samples, n_censored, n_illiquid = build_symbol_dataset(
            bars_by_symbol[symbol].reset_index(drop=True), daily_by_symbol[symbol], context, allowed,
            affected[affected["symbol"] == symbol], strategy, costs, limits, calendar, every)
        report.symbols += 1
        report.samples += n_samples
        report.censored += n_censored
        report.illiquid += n_illiquid
        if len(dataset):
            symbol_datasets.append(dataset)
    data = pd.concat(symbol_datasets, ignore_index=True) if symbol_datasets else pd.DataFrame()
    # 결정 시각 순 (같은 시각이면 종목 코드 순): 워크포워드가 시간 순서로 자를 수 있게
    if len(data):
        data = data.sort_values(["end_ts", "symbol"], kind="stable").reset_index(drop=True)
    report.labeled = len(data)
    return data, report
