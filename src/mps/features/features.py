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

KEY_COLUMNS: list[str] = ["symbol", "day", "bar_idx", "end_ts", "open", "high", "low", "close", "volume", "atr", "vwap",
                          "or_high", "or_low", "daily_atr", "daily_ma", "prev_close"]
DAILY_STAT_COLUMNS: list[str] = ["prev_close", "prev_ret", "prev_range", "daily_atr", "daily_ma"]


def feature_columns(fp: FeatureParams) -> list[str]:
    """모델 입력으로 쓰는 피처 이름 목록 (순서 고정)."""
    cols = [f"ret_{w}" for w in fp.return_windows]
    cols += ["atr_pct", "rv", "vwap_dist_atr", "ret_from_open", "dist_high_atr", "dist_low_atr",
             "or_pos", "or_width_atr"]
    cols += [f"flow_{w}" for w in fp.flow_windows]
    cols += ["flow_day", "book_imb", "book_imb_mean", "spread_bp", "rel_volume",
             "minutes_since_open", "minutes_to_close", "gap", "prev_ret", "prev_range"]
    return cols


def _roll(s: pd.Series, keys: list[pd.Series], w: int, how: str) -> pd.Series:
    # 종목·날짜가 하나뿐이면(실시간 엔진) groupby 없이 바로 계산한다. 결과는 같다
    if all(k.nunique(dropna=False) <= 1 for k in keys):
        return getattr(s.rolling(w, min_periods=1), how)()
    r = s.groupby(keys, sort=False).rolling(w, min_periods=1)
    out = getattr(r, how)()
    return out.reset_index(level=list(range(len(keys))), drop=True).sort_index()


def compute_features(bars: pd.DataFrame, daily: pd.DataFrame, fp: FeatureParams, n_bars_per_day: int) -> pd.DataFrame:
    """분봉 피처를 계산한다.

    입력
      bars: mps.features.bars.BAR_COLUMNS 형식 (여러 날·여러 종목 가능, 종목·날짜·bar_idx 순서로 정렬)
      daily: 일봉 요약 (symbol, day, open, high, low, close, volume). 당일 행이 있어도 쓰지 않는다
      fp: 피처 창 설정
      n_bars_per_day: 하루 접속매매 분봉 수 (minutes_to_close 계산용)
    출력: bars 와 같은 행 순서의 DataFrame = KEY_COLUMNS + feature_columns(fp). 단위는 컬럼별 주석 참조
    """
    b = bars.reset_index(drop=True)
    keys = [b["symbol"], b["day"]]
    g = lambda s: s.groupby(keys, sort=False)  # noqa: E731

    high = b["high"].astype(float)
    low = b["low"].astype(float)
    close = b["close"].astype(float)
    open_ = b["open"].astype(float)
    logc = np.log(close)

    out = pd.DataFrame({c: b[c] for c in ("symbol", "day", "bar_idx", "end_ts", "open", "high", "low", "close",
                                          "volume")})

    # 수익률 (로그, 같은 날 안에서만)
    for w in fp.return_windows:
        out[f"ret_{w}"] = logc - g(logc).shift(w)

    # ATR (원) 과 실현 변동성
    prev_c = g(close).shift(1)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    atr = _roll(tr, keys, fp.atr_window, "mean")
    atr = atr.where(atr > 0)  # 0 이면 나눗셈 피처가 무한대가 되지 않게 NaN
    out["atr"] = atr
    out["atr_pct"] = atr / close
    r1 = logc - g(logc).shift(1)
    out["rv"] = _roll(r1, keys, fp.vol_window, "std")

    # VWAP (당일 누적)
    cum_val = g(b["value"].astype(float)).cumsum()
    cum_vol = g(b["volume"].astype(float)).cumsum()
    vwap = (cum_val / cum_vol.where(cum_vol > 0)).fillna(close)
    out["vwap"] = vwap
    out["vwap_dist_atr"] = (close - vwap) / atr

    # 당일 시가·고저 대비 위치
    day_open = g(open_).transform("first")
    out["ret_from_open"] = np.log(close / day_open)
    out["dist_high_atr"] = (g(high).cummax() - close) / atr
    out["dist_low_atr"] = (close - g(low).cummin()) / atr

    # 시가 범위: 첫 n 분이 끝난 뒤부터만 값이 있다
    n = fp.opening_range_minutes
    in_or = b["bar_idx"] < n
    # cummax/cummin 은 NaN 자리를 NaN 으로 두므로 같은 날 안에서 앞 값으로 채운다
    or_high = g(g(high.where(in_or)).cummax()).ffill()
    or_low = g(g(low.where(in_or)).cummin()).ffill()
    ready = b["bar_idx"] >= n - 1
    or_high, or_low = or_high.where(ready), or_low.where(ready)
    out["or_high"], out["or_low"] = or_high, or_low
    width = (or_high - or_low)
    out["or_pos"] = (close - or_low) / width.where(width > 0)
    out["or_width_atr"] = width / atr

    # 체결 수급: (매수 주도 − 매도 주도) / 합
    net = (b["buy_vol"] - b["sell_vol"]).astype(float)
    tot = (b["buy_vol"] + b["sell_vol"]).astype(float)
    for w in fp.flow_windows:
        num, den = _roll(net, keys, w, "sum"), _roll(tot, keys, w, "sum")
        out[f"flow_{w}"] = num / den.where(den > 0)
    cnet, ctot = g(net).cumsum(), g(tot).cumsum()
    out["flow_day"] = cnet / ctot.where(ctot > 0)

    # 호가
    bq, aq = b["bid_qty"].astype(float), b["ask_qty"].astype(float)
    imb = (bq - aq) / (bq + aq).where((bq + aq) > 0)
    out["book_imb"] = imb
    out["book_imb_mean"] = _roll(imb, keys, fp.book_window, "mean")
    out["spread_bp"] = (b["ask1"] - b["bid1"]) / close * 1e4

    # 상대 거래량: 최근 rel_volume_window 분 평균 / 당일 누적 평균
    vol = b["volume"].astype(float)
    recent = _roll(vol, keys, fp.rel_volume_window, "mean")
    day_mean = cum_vol / (b["bar_idx"] + 1)
    out["rel_volume"] = recent / day_mean.where(day_mean > 0)

    # 시간
    out["minutes_since_open"] = (b["bar_idx"] + 1).astype(float)
    out["minutes_to_close"] = (n_bars_per_day - (b["bar_idx"] + 1)).astype(float)

    # 이전 거래일 일봉 (결정일보다 앞선 마지막 일봉만)
    out = _merge_prev_daily(out, daily, day_open, fp)

    return out[KEY_COLUMNS + feature_columns(fp)]


def daily_stats(daily: pd.DataFrame, fp: FeatureParams) -> pd.DataFrame:
    """일봉별 통계. 각 행은 그 날 종가까지 포함해 계산한다 (사용하는 쪽이 결정일보다 앞선 행만 써야 한다).

    입력: daily (symbol, day, open, high, low, close), fp (daily_atr_window, daily_ma_window)
    출력: symbol, day + DAILY_STAT_COLUMNS
      prev_close: 그 날 종가(원), prev_ret: 전일 대비 로그수익률, prev_range: (고가−저가)/종가,
      daily_atr: 일 ATR(원, 창이 다 차야 값), daily_ma: 종가 이동평균(원, 창이 다 차야 값)
    """
    d = daily.assign(day=pd.to_datetime(daily["day"]).astype("datetime64[ns]"))
    d = d.sort_values(["symbol", "day"]).reset_index(drop=True)
    pc = d.groupby("symbol")["close"].shift(1)
    d["prev_ret"] = np.log(d["close"] / pc)
    d["prev_range"] = (d["high"] - d["low"]) / d["close"]
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    sym = d["symbol"]
    d["daily_atr"] = tr.groupby(sym).transform(lambda x: x.rolling(fp.daily_atr_window).mean())
    d["daily_ma"] = d["close"].astype(float).groupby(sym).transform(lambda x: x.rolling(fp.daily_ma_window).mean())
    d = d.rename(columns={"close": "prev_close"})
    return d[["symbol", "day", *DAILY_STAT_COLUMNS]]


def daily_stats_before(daily: pd.DataFrame, fp: FeatureParams, symbol: str, day: pd.Timestamp) -> dict[str, float]:
    """day 보다 앞선 마지막 일봉 기준 통계 (DAILY_STAT_COLUMNS → 값, 없으면 NaN). 실시간 엔진의 장 시작 전 갱신용."""
    st = daily_stats(daily[daily["symbol"] == symbol], fp)
    st = st[st["day"] < pd.Timestamp(day)]
    if st.empty:
        return {c: float("nan") for c in DAILY_STAT_COLUMNS}
    return {c: float(st[c].iloc[-1]) for c in DAILY_STAT_COLUMNS}


def _merge_prev_daily(out: pd.DataFrame, daily: pd.DataFrame, day_open: pd.Series, fp: FeatureParams) -> pd.DataFrame:
    d = daily_stats(daily, fp)

    left = out.assign(_row=np.arange(len(out)), _open=day_open.to_numpy(),
                      day=pd.to_datetime(out["day"]).astype("datetime64[ns]")).sort_values("day", kind="stable")
    merged = pd.merge_asof(left, d.sort_values("day"), on="day", by="symbol", allow_exact_matches=False)
    merged = merged.sort_values("_row").reset_index(drop=True)
    merged["gap"] = np.log(merged["_open"] / merged["prev_close"])
    return merged.drop(columns=["_row", "_open"])
