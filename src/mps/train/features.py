"""피처: 모든 분봉 칸에서, 그 칸이 끝난 시각까지 알 수 있는 값만으로 계산한다.

- 입력: data.load_bars 결과(종목·날마다 381칸 고정), data.daily_stats 결과(전일까지 일봉 값)
- 출력: 종목·날·칸마다 한 행. 결정 시각 = 그 칸 분봉이 끝난 시각, 진입은 다음 칸 시가 (labels 단계)
- DB 테이블은 읽거나 쓰지 않는다
- 미래 정보 차단: 모든 창 계산은 같은 날 그 칸까지의 누적합 차이로만 한다 (뒤 칸·다음 날 값을 보지 않는다)
  - 일 단위 값(일 ATR, 이동평균 위치)은 daily_stats 가 이미 하루 뒤로 밀어 두었다
  - tests/test_train_features.py 가 "뒤 칸을 바꿔도 앞 칸 피처가 그대로"인지 확인한다
- 규칙 신호(sig_*)는 A 방식의 후보 필터이자 C 방식의 피처다
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.train.settings import Strategy

# 모든 방식(A·B·C)이 쓰는 피처 이름은 feature_columns(strategy) 로 얻는다
SIGNAL_COLUMNS: tuple[str, ...] = ("sig_orb", "sig_vwap")
# 피처 표의 키 열
KEY_COLUMNS: tuple[str, ...] = ("symbol", "date", "slot", "ts")


def feature_columns(strategy: Strategy, with_signals: bool) -> list[str]:
    """모델 입력 피처 이름. with_signals 면 규칙 신호도 넣는다 (C 방식)."""
    windows = strategy.features.return_windows
    names = [f"ret_{w}" for w in windows]
    names += ["ret_open", "gap_open", "vol", "rel_volume", "vwap_dist", "or_pos", "or_break_atr",
              "day_high_dist", "day_low_dist", "slot_frac", "atr_rate", "ma_gap"]
    names += [f"ctx_ret_{w}" for w in windows] + ["ctx_ret_open"]
    if with_signals:
        names += list(SIGNAL_COLUMNS)
    return names


def compute_features(bars: pd.DataFrame, daily: pd.DataFrame, strategy: Strategy) -> pd.DataFrame:
    """모든 종목·날·칸의 피처.

    입력: bars (load_bars 출력, 종목·날마다 같은 칸 수, symbol·date·slot 순), daily (daily_stats 출력),
          strategy (피처·신호 파라미터)
    출력: KEY_COLUMNS + close + prev_close + 피처 + 신호. 맥락 종목 행도 포함된다 (표본에서 빼는 것은 dataset 단계)
    예외: 종목·날마다 칸 수가 다르면 ValueError
    """
    if bars.empty:
        return pd.DataFrame(columns=[*KEY_COLUMNS, "close", "prev_close", *feature_columns(strategy, True)])
    n_slots = int(bars["slot"].max()) + 1
    if len(bars) % n_slots:
        raise ValueError("종목·날마다 칸 수가 같아야 합니다 (data.load_bars 출력)")
    n_days = len(bars) // n_slots
    shape = (n_days, n_slots)

    def grid(column: str) -> np.ndarray:
        return bars[column].to_numpy(np.float64).reshape(shape)

    open_, high, low, close = grid("open"), grid("high"), grid("low"), grid("close")
    volume, value = grid("volume"), grid("acml_value")
    prev_close = grid("prev_close")[:, :1]
    pairs = bars[["symbol", "date"]].iloc[::n_slots].reset_index(drop=True)
    stats = pairs.merge(daily, on=["symbol", "date"], how="left")
    atr_rate = stats["atr_rate"].to_numpy(np.float64)[:, None] * np.ones(shape)
    ma_gap = stats["ma_gap"].to_numpy(np.float64)[:, None] * np.ones(shape)
    # 일 ATR 은 전일 종가 대비 비율이라 분봉 가격 규모(원)로 바꿔 쓴다
    atr_won = atr_rate * prev_close

    params = strategy.features
    out: dict[str, np.ndarray] = {}
    for w in params.return_windows:
        out[f"ret_{w}"] = _lag_return(close, w)
    out["ret_open"] = close / open_[:, :1] - 1
    out["gap_open"] = (open_[:, :1] / np.where(prev_close > 0, prev_close, np.nan) - 1) * np.ones(shape)
    out["vol"] = _rolling_std(_lag_return(close, 1), params.vol_window)
    out["rel_volume"] = _rolling_mean(volume, params.rel_volume_window) / _expanding_mean(volume)
    cum_volume = np.cumsum(volume, axis=1)
    # acml_value 는 그 분까지 누적 거래대금 (KIS 분봉 응답). 거래가 아직 없으면 VWAP 을 정할 수 없다
    vwap = np.where(cum_volume > 0, value / np.where(cum_volume > 0, cum_volume, 1), np.nan)
    out["vwap_dist"] = close / vwap - 1
    or_end = params.opening_range_minutes - 1
    or_high = _prefix_until(np.maximum.accumulate(high, axis=1), or_end)
    or_low = _prefix_until(np.minimum.accumulate(low, axis=1), or_end)
    or_span = or_high - or_low
    out["or_pos"] = np.where(or_span > 0, (close - or_low) / np.where(or_span > 0, or_span, 1), np.nan)
    out["or_break_atr"] = (close - or_high) / np.where(atr_won > 0, atr_won, np.nan)
    out["day_high_dist"] = close / np.maximum.accumulate(high, axis=1) - 1
    out["day_low_dist"] = close / np.minimum.accumulate(low, axis=1) - 1
    out["slot_frac"] = np.broadcast_to(np.arange(n_slots) / (n_slots - 1), shape).copy()
    out["atr_rate"] = atr_rate
    out["ma_gap"] = ma_gap

    sig = strategy.signals
    # ORB: 시가 범위가 끝난 뒤 처음으로 상단 + 폭을 넘어선 칸 (계속 위에 있는 칸은 신호가 아니다)
    above = (out["or_break_atr"] > sig.orb_min_break_atr) & ~np.isnan(or_high)
    out["sig_orb"] = (above & ~_shift_right(above, 1, False)).astype(np.float64)
    # VWAP 눌림: 최근 trend_window 분 상승 중, 저가가 VWAP 에 일 ATR 의 일정 배수 이내로 다가왔고 종가는 VWAP 위
    trend = _lag_return(close, sig.vwap_trend_window)
    near = (low - vwap) <= sig.vwap_max_dist_atr * atr_won
    out["sig_vwap"] = ((trend > 0) & near & (close > vwap)).astype(np.float64)

    frame = bars[list(KEY_COLUMNS)].reset_index(drop=True).copy()
    frame["close"] = bars["close"].to_numpy()
    frame["prev_close"] = bars["prev_close"].to_numpy()
    for name, values in out.items():
        frame[name] = values.reshape(-1)
    return _attach_context(frame, params.context_symbol, params.return_windows)


def _attach_context(frame: pd.DataFrame, context_symbol: str, windows: tuple[int, ...]) -> pd.DataFrame:
    """맥락 종목의 같은 날·같은 칸 수익률을 모든 종목 행에 붙인다 (같은 시각까지의 값이라 미래 정보가 아니다)."""
    names = [f"ret_{w}" for w in windows] + ["ret_open"]
    context = frame.loc[frame["symbol"] == context_symbol, ["date", "slot", *names]]
    context = context.rename(columns={name: f"ctx_{name}" for name in names})
    return frame.merge(context, on=["date", "slot"], how="left")


# ----- 같은 날 안에서 그 칸까지만 보는 창 계산 (배열 모양: 날 × 칸) -----

def _shift_right(values: np.ndarray, k: int, fill: float | bool) -> np.ndarray:
    """칸 축으로 k 칸 뒤로 민다 (t 칸에 t−k 칸 값). 앞쪽은 fill."""
    shifted = np.full_like(values, fill)
    if k < values.shape[1]:
        shifted[:, k:] = values[:, :-k]
    return shifted


def _lag_return(close: np.ndarray, k: int) -> np.ndarray:
    """t 칸 종가 / t−k 칸 종가 − 1. 같은 날 t−k 칸이 없으면 NaN."""
    return close / _shift_right(close, k, np.nan) - 1


def _window_sum(values: np.ndarray, w: int) -> np.ndarray:
    """t−w+1 ~ t 칸 합 (NaN 없는 입력). 칸이 w 개 안 되면 NaN."""
    csum = np.cumsum(values, axis=1)
    out = csum - _shift_right(csum, w, 0.0)
    out[:, : w - 1] = np.nan
    return out


def _rolling_mean(values: np.ndarray, w: int) -> np.ndarray:
    return _window_sum(values, w) / w


def _expanding_mean(values: np.ndarray) -> np.ndarray:
    """그날 처음 ~ t 칸 평균. 0 이면 NaN (나눗셈 분모로 쓴다)."""
    mean = np.cumsum(values, axis=1) / np.arange(1, values.shape[1] + 1)
    return np.where(mean > 0, mean, np.nan)


def _rolling_std(values: np.ndarray, w: int) -> np.ndarray:
    """t−w+1 ~ t 칸 표준편차 (모집단). 창 안에 NaN 이 있으면 NaN."""
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0)
    count = _window_sum(valid.astype(np.float64), w)
    mean = _window_sum(filled, w) / w
    square = _window_sum(filled ** 2, w) / w
    std = np.sqrt(np.maximum(square - mean ** 2, 0.0))
    return np.where(count == w, std, np.nan)


def _prefix_until(running: np.ndarray, end: int) -> np.ndarray:
    """0~end 칸 누적값(running[:, end])을 end 칸부터 쓴다. end 전 칸은 아직 정해지지 않아 NaN."""
    out = np.full_like(running, np.nan)
    out[:, end:] = running[:, end:end + 1]
    return out
