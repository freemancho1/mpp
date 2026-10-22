"""분봉 피처 (인과적).

규칙
- 분봉 i 의 피처는 분봉 i 의 끝 시각(end_ts)에 알 수 있는 정보만 쓴다: 같은 날 0..i 분봉, 이전 거래일 일봉
- 당일 일봉(종가 등)은 장 마감 후에 확정되므로 쓰지 않는다. 일봉 피처는 "결정일보다 앞선 마지막 일봉"에서 가져온다
- 청산 계산용 일봉 값(daily_atr, daily_ma, prev_close, 단위 원)도 같은 규칙으로 붙인다. 모델 입력은 아니다
- 장중 창(rolling)은 날짜가 바뀌면 새로 시작한다
- 정규화·스케일링은 여기서 하지 않는다 (학습 구간에서만 구해야 하므로 models 단계에서 한다)

이 함수는 배치(학습·백테스트)와 실시간 엔진이 함께 쓴다. 실시간 엔진은 그 시점까지의 분봉만 넘긴다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.common.config import FeatureParams

# 피처와 함께 남기는 열: 식별자, 가격, 그리고 청산 규칙·셋업 탐지가 쓰는 원 단위 값 (모델 입력 아님)
KEY_COLUMNS: list[str] = ["symbol", "day", "bar_idx", "end_ts", "open", "high", "low", "close", "volume", "atr", "vwap",
                          "or_high", "or_low", "daily_atr", "daily_ma", "prev_close"]
# 전 거래일 일봉에서 만드는 값
DAILY_STAT_COLUMNS: list[str] = ["prev_close", "prev_ret", "prev_range", "daily_atr", "daily_ma"]


def feature_columns(feature_params: FeatureParams) -> list[str]:
    """모델 입력으로 쓰는 피처 이름 목록 (순서 고정)."""
    # 최근 수익률 (분 창별)
    columns = [f"ret_{window}" for window in feature_params.return_windows]
    # 변동성·당일 위치
    columns += ["atr_pct", "rv", "vwap_dist_atr", "ret_from_open", "dist_high_atr", "dist_low_atr",
                "or_pos", "or_width_atr"]
    # 체결 수급 (틱에서만 만들 수 있다)
    columns += [f"flow_{window}" for window in feature_params.flow_windows]
    # 수급 누적·호가·거래량·시간·전일 정보
    columns += ["flow_day", "book_imb", "book_imb_mean", "spread_bp", "rel_volume",
                "minutes_since_open", "minutes_to_close", "gap", "prev_ret", "prev_range"]
    return columns


def _rolling_within_day(series: pd.Series, keys: list[pd.Series], window: int, how: str) -> pd.Series:
    """같은 종목·같은 날 안에서만 굴리는 rolling 집계 (how: "mean" | "std" | "sum").

    min_periods=1: 장 초반 창이 덜 차도 있는 만큼으로 계산한다 (전날 값을 끌어오지 않는다).
    """
    # 종목·날짜가 하나뿐이면(실시간 엔진) groupby 없이 바로 계산한다. 결과는 같다
    if all(key.nunique(dropna=False) <= 1 for key in keys):
        return getattr(series.rolling(window, min_periods=1), how)()
    rolling = series.groupby(keys, sort=False).rolling(window, min_periods=1)
    result = getattr(rolling, how)()
    # groupby-rolling 은 그룹 키를 인덱스 앞에 붙이므로 떼고 원래 행 순서로 되돌린다
    return result.reset_index(level=list(range(len(keys))), drop=True).sort_index()


def compute_features(bars: pd.DataFrame, daily: pd.DataFrame, fp: FeatureParams, n_bars_per_day: int) -> pd.DataFrame:
    """분봉 피처를 계산한다.

    입력
      bars: mps.features.bars.BAR_COLUMNS 형식 (여러 날·여러 종목 가능, 종목·날짜·bar_idx 순서로 정렬)
      daily: 일봉 요약 (symbol, day, open, high, low, close, volume). 당일 행이 있어도 쓰지 않는다
      fp: 피처 창 설정 (FeatureParams)
      n_bars_per_day: 하루 접속매매 분봉 수 (minutes_to_close 계산용)
    출력: bars 와 같은 행 순서의 DataFrame = KEY_COLUMNS + feature_columns(fp). 단위는 컬럼별 주석 참조
    """
    feature_params = fp
    bars = bars.reset_index(drop=True)
    # 모든 장중 계산은 (종목, 날짜) 묶음 안에서만 한다 → 전날 분봉이 오늘 창에 섞이지 않는다
    keys = [bars["symbol"], bars["day"]]

    def by_day(series: pd.Series) -> pd.core.groupby.SeriesGroupBy:
        """종목·날짜별 묶음 (shift·cumsum·first 등을 날짜 경계 안에서 하게 한다)."""
        return series.groupby(keys, sort=False)

    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)
    log_close = np.log(close)

    out = pd.DataFrame({column: bars[column] for column in ("symbol", "day", "bar_idx", "end_ts", "open", "high",
                                                            "low", "close", "volume")})

    # 수익률 (로그, 같은 날 안에서만): ret_w = log(지금 종가 / w분 전 종가). 장 초반 w분은 NaN
    for window in feature_params.return_windows:
        out[f"ret_{window}"] = log_close - by_day(log_close).shift(window)

    # ATR (원): 진폭(TR) = max(고−저, |고−직전 종가|, |저−직전 종가|) 의 최근 평균
    prev_close_in_day = by_day(close).shift(1)
    true_range = pd.concat([high - low, (high - prev_close_in_day).abs(), (low - prev_close_in_day).abs()],
                           axis=1).max(axis=1)
    atr = _rolling_within_day(true_range, keys, feature_params.atr_window, "mean")
    atr = atr.where(atr > 0)  # 0 이면 ATR 로 나누는 피처가 무한대가 되지 않게 NaN
    out["atr"] = atr
    out["atr_pct"] = atr / close   # 가격 대비 ATR (종목 간 비교 가능)
    # 실현 변동성: 1분 로그수익률의 최근 표준편차
    one_minute_return = log_close - by_day(log_close).shift(1)
    out["rv"] = _rolling_within_day(one_minute_return, keys, feature_params.vol_window, "std")

    # VWAP (당일 누적 거래대금 ÷ 누적 거래량): 그날 평균 체결가
    cum_value = by_day(bars["value"].astype(float)).cumsum()
    cum_volume = by_day(bars["volume"].astype(float)).cumsum()
    # 아직 거래가 없으면 종가로 둔다
    vwap = (cum_value / cum_volume.where(cum_volume > 0)).fillna(close)
    out["vwap"] = vwap
    out["vwap_dist_atr"] = (close - vwap) / atr   # VWAP 위·아래로 ATR 몇 배 떨어졌나

    # 당일 시가·고저 대비 위치
    day_open = by_day(open_).transform("first")
    out["ret_from_open"] = np.log(close / day_open)
    out["dist_high_atr"] = (by_day(high).cummax() - close) / atr   # 지금까지 최고가에서 얼마나 내려왔나
    out["dist_low_atr"] = (close - by_day(low).cummin()) / atr     # 지금까지 최저가에서 얼마나 올라왔나

    # 시가 범위(opening range): 첫 n 분의 고가·저가. 첫 n 분이 끝난 뒤부터만 값이 있다
    or_minutes = feature_params.opening_range_minutes
    in_opening_range = bars["bar_idx"] < or_minutes
    # 범위 안 분봉만 남겨 누적 최고·최저를 구하고, 범위가 끝난 뒤에는 마지막 값을 그대로 이어 쓴다
    # (cummax/cummin 은 NaN 자리를 NaN 으로 두므로 같은 날 안에서 앞 값으로 채운다)
    or_high = by_day(by_day(high.where(in_opening_range)).cummax()).ffill()
    or_low = by_day(by_day(low.where(in_opening_range)).cummin()).ffill()
    # 범위가 아직 다 차지 않은 분봉(첫 n-1 분)은 값이 없어야 한다 (미완성 범위를 쓰지 않음)
    range_complete = bars["bar_idx"] >= or_minutes - 1
    or_high, or_low = or_high.where(range_complete), or_low.where(range_complete)
    out["or_high"], out["or_low"] = or_high, or_low
    or_width = or_high - or_low
    out["or_pos"] = (close - or_low) / or_width.where(or_width > 0)   # 범위 안 위치 (0 = 바닥, 1 = 꼭대기)
    out["or_width_atr"] = or_width / atr

    # 체결 수급: (매수 주도 − 매도 주도) / 합. KIS 분봉에는 없어 NaN 이 된다
    net_flow = (bars["buy_vol"] - bars["sell_vol"]).astype(float)
    total_flow = (bars["buy_vol"] + bars["sell_vol"]).astype(float)
    for window in feature_params.flow_windows:
        net_sum = _rolling_within_day(net_flow, keys, window, "sum")
        total_sum = _rolling_within_day(total_flow, keys, window, "sum")
        out[f"flow_{window}"] = net_sum / total_sum.where(total_sum > 0)
    cum_net, cum_total = by_day(net_flow).cumsum(), by_day(total_flow).cumsum()
    out["flow_day"] = cum_net / cum_total.where(cum_total > 0)

    # 호가: 매수 잔량 − 매도 잔량 비율, 스프레드 (KIS 분봉에는 없어 NaN)
    bid_qty, ask_qty = bars["bid_qty"].astype(float), bars["ask_qty"].astype(float)
    book_imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty).where((bid_qty + ask_qty) > 0)
    out["book_imb"] = book_imbalance
    out["book_imb_mean"] = _rolling_within_day(book_imbalance, keys, feature_params.book_window, "mean")
    out["spread_bp"] = (bars["ask1"] - bars["bid1"]) / close * 1e4   # 스프레드 (bp = 0.01%)

    # 상대 거래량: 최근 rel_volume_window 분 평균 / 당일 누적 평균 (1 보다 크면 거래가 몰리는 중)
    volume = bars["volume"].astype(float)
    recent_mean = _rolling_within_day(volume, keys, feature_params.rel_volume_window, "mean")
    day_mean = cum_volume / (bars["bar_idx"] + 1)
    out["rel_volume"] = recent_mean / day_mean.where(day_mean > 0)

    # 시간: 장 시작 후 몇 분째, 마감까지 몇 분 남았나 (분봉 끝 시각 기준)
    out["minutes_since_open"] = (bars["bar_idx"] + 1).astype(float)
    out["minutes_to_close"] = (n_bars_per_day - (bars["bar_idx"] + 1)).astype(float)

    # 이전 거래일 일봉 (결정일보다 앞선 마지막 일봉만)
    out = _merge_prev_daily(out, daily, day_open, feature_params)

    return out[KEY_COLUMNS + feature_columns(feature_params)]


def daily_stats(daily: pd.DataFrame, fp: FeatureParams) -> pd.DataFrame:
    """일봉별 통계. 각 행은 그 날 종가까지 포함해 계산한다 (사용하는 쪽이 결정일보다 앞선 행만 써야 한다).

    입력: daily (symbol, day, open, high, low, close), fp (daily_atr_window, daily_ma_window)
    출력: symbol, day + DAILY_STAT_COLUMNS
      prev_close: 그 날 종가(원), prev_ret: 전일 대비 로그수익률, prev_range: (고가−저가)/종가,
      daily_atr: 일 ATR(원, 창이 다 차야 값), daily_ma: 종가 이동평균(원, 창이 다 차야 값)
    """
    stats = daily.assign(day=pd.to_datetime(daily["day"]).astype("datetime64[ns]"))
    stats = stats.sort_values(["symbol", "day"]).reset_index(drop=True)
    # 같은 종목의 전날 종가
    prev_close = stats.groupby("symbol")["close"].shift(1)
    stats["prev_ret"] = np.log(stats["close"] / prev_close)
    stats["prev_range"] = (stats["high"] - stats["low"]) / stats["close"]
    # 일 ATR: 갭까지 포함한 진폭의 window 일 평균. 창이 다 차지 않으면 NaN (진입하지 않는다)
    true_range = pd.concat([stats["high"] - stats["low"], (stats["high"] - prev_close).abs(),
                            (stats["low"] - prev_close).abs()], axis=1).max(axis=1)
    symbol = stats["symbol"]
    stats["daily_atr"] = true_range.groupby(symbol).transform(lambda x: x.rolling(fp.daily_atr_window).mean())
    stats["daily_ma"] = stats["close"].astype(float).groupby(symbol).transform(
        lambda x: x.rolling(fp.daily_ma_window).mean())
    # 이 행의 종가 = 다음 거래일 입장에서 "전일 종가"
    stats = stats.rename(columns={"close": "prev_close"})
    return stats[["symbol", "day", *DAILY_STAT_COLUMNS]]


def daily_stats_before(daily: pd.DataFrame, fp: FeatureParams, symbol: str, day: pd.Timestamp) -> dict[str, float]:
    """day 보다 앞선 마지막 일봉 기준 통계 (DAILY_STAT_COLUMNS → 값, 없으면 NaN). 실시간 엔진의 장 시작 전 갱신용."""
    stats = daily_stats(daily[daily["symbol"] == symbol], fp)
    # 당일 행은 쓰지 않는다 (strictly before)
    stats = stats[stats["day"] < pd.Timestamp(day)]
    if stats.empty:
        return {column: float("nan") for column in DAILY_STAT_COLUMNS}
    return {column: float(stats[column].iloc[-1]) for column in DAILY_STAT_COLUMNS}


def _merge_prev_daily(out: pd.DataFrame, daily: pd.DataFrame, day_open: pd.Series,
                      feature_params: FeatureParams) -> pd.DataFrame:
    """분봉마다 "그 날보다 앞선 마지막 일봉"의 통계를 붙이고 시가 갭을 계산한다."""
    stats = daily_stats(daily, feature_params)

    # merge_asof 는 정렬된 키가 필요하다. 원래 순서를 _row 로 기억해 두었다가 되돌린다
    left = out.assign(_row=np.arange(len(out)), _open=day_open.to_numpy(),
                      day=pd.to_datetime(out["day"]).astype("datetime64[ns]")).sort_values("day", kind="stable")
    # allow_exact_matches=False: 같은 날 일봉은 붙이지 않는다 (당일 종가는 장 마감 후에야 안다 → 미래 정보)
    merged = pd.merge_asof(left, stats.sort_values("day"), on="day", by="symbol", allow_exact_matches=False)
    merged = merged.sort_values("_row").reset_index(drop=True)
    # 갭 = log(오늘 시가 / 전일 종가)
    merged["gap"] = np.log(merged["_open"] / merged["prev_close"])
    return merged.drop(columns=["_row", "_open"])
