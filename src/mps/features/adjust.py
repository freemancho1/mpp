"""분봉 가격 기준 변경일(분할·병합 등) 찾기.

- KIS 분봉은 수정주가가 아니다. 분할·병합 뒤에는 전날까지의 분봉 가격과 기준이 다르다
- 수정주가 일봉 스냅숏 종가 ÷ 분봉 일 종가(15:30 단일가) 비율이 전 거래일과 달라진 날을 기준 변경일로 본다
- 기준 변경일부터 일봉 통계 창(daily_atr_window, daily_ma_window 중 긴 것) 동안은 전일 기반 피처가 두 기준을 섞으므로
  그 종목·날짜의 전일 기반 피처를 NaN 으로 둔다 (라벨은 daily_atr 이 없으면 만들지 않으므로 학습에서도 빠진다)
- 스냅숏은 나중에 받은 것이지만 "기준이 바뀐 날" 표시에만 쓰고 피처 값에는 넣지 않는다. 표시도 그 날 이후 행에만
  영향을 주므로 결정 시점 이전 정보만 쓰는 규칙을 어기지 않는다 (분할 공시는 실행일 전에 알려진다)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from mps.common.timeutil import from_epoch_ns, to_kst

# 전일 기반 피처 (compute_features 출력 중 전 거래일 일봉으로 만든 것)
PREV_DAY_COLUMNS: tuple[str, ...] = ("gap", "prev_ret", "prev_range", "prev_close", "daily_atr", "daily_ma")


def snapshot_daily_close(snapshot: pd.DataFrame) -> pd.DataFrame:
    """일봉 스냅숏(DAILY_COLUMNS) → symbol, day(Timestamp), adj_close."""
    days = [to_kst(from_epoch_ns(int(t))).date() for t in snapshot["ts"]]
    return pd.DataFrame({"symbol": snapshot["symbol"].astype(str).to_numpy(), "day": pd.to_datetime(days),
                         "adj_close": snapshot["close"].to_numpy(np.int64)})


def basis_breaks(minute_daily: pd.DataFrame, adj_daily: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """가격 기준 변경일 목록.

    입력: minute_daily (symbol, day, close: 분봉 일 종가, 원), adj_daily (symbol, day, adj_close: 수정주가 종가, 원),
          tolerance (비율 변화 허용치, 예 0.005 = 0.5%)
    출력: symbol, day, ratio_change (오늘 비율 ÷ 전 거래일 비율). 두 자료 모두 있는 날끼리만 비교한다
    """
    minute_close = minute_daily[["symbol", "day", "close"]].assign(day=lambda frame: pd.to_datetime(frame["day"]))
    joined = minute_close.merge(adj_daily, on=["symbol", "day"], how="inner")
    joined = joined.sort_values(["symbol", "day"], kind="stable")
    # 수정주가 ÷ 원 가격 비율. 분할·병합이 없으면 날마다 같고, 있으면 그날 비율이 바뀐다
    joined["ratio"] = joined["adj_close"] / joined["close"]
    joined["ratio_change"] = joined["ratio"] / joined.groupby("symbol")["ratio"].shift(1)
    # 반올림 차이(허용치 이내)는 무시한다
    breaks = joined[(joined["ratio_change"] - 1).abs() > tolerance]
    return breaks[["symbol", "day", "ratio_change"]].reset_index(drop=True)


def affected_rows(breaks: pd.DataFrame, symbol_days: pd.DataFrame, window: int) -> pd.DataFrame:
    """기준 변경일부터 그 종목의 거래일 window 개 동안의 (symbol, day) 목록.

    입력: breaks (basis_breaks 출력), symbol_days (symbol, day: 그 종목에 분봉이 있는 날), window (거래일 수)
    """
    if breaks.empty:
        return pd.DataFrame(columns=["symbol", "day"])
    days_by_symbol = (symbol_days[["symbol", "day"]].drop_duplicates()
                      .assign(day=lambda frame: pd.to_datetime(frame["day"])))
    days_by_symbol = days_by_symbol.sort_values(["symbol", "day"], kind="stable").reset_index(drop=True)
    # 종목마다 거래일 순번 (달력이 아니라 그 종목의 거래일 수로 창을 센다)
    days_by_symbol["day_number"] = days_by_symbol.groupby("symbol").cumcount()
    break_numbers = (breaks.merge(days_by_symbol, on=["symbol", "day"], how="inner")[["symbol", "day_number"]]
                     .rename(columns={"day_number": "break_number"}))
    joined = days_by_symbol.merge(break_numbers, on="symbol")
    # 기준 변경일부터 window 거래일 동안
    in_window = ((joined["day_number"] >= joined["break_number"])
                 & (joined["day_number"] < joined["break_number"] + window))
    return joined.loc[in_window, ["symbol", "day"]].drop_duplicates().reset_index(drop=True)


def mask_prev_day_features(features: pd.DataFrame, affected: pd.DataFrame,
                           columns: Sequence[str] = PREV_DAY_COLUMNS) -> pd.DataFrame:
    """affected 의 종목·날짜 행에서 전일 기반 피처를 NaN 으로 바꾼 사본."""
    out = features.copy()
    if affected.empty:
        return out
    affected_keys = pd.MultiIndex.from_frame(affected.assign(day=pd.to_datetime(affected["day"]))[["symbol", "day"]])
    is_affected = pd.MultiIndex.from_arrays([out["symbol"], pd.to_datetime(out["day"])]).isin(affected_keys)
    present = [column for column in columns if column in out.columns]
    out.loc[is_affected, present] = np.nan
    return out
