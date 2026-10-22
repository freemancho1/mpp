"""셋업 탐지 (진입 후보). 롱 전용.

셋업은 넓게 찾고, 진입 여부는 메타 모델이 거른다 (README 3.1).
모든 조건은 분봉 i 의 피처만 쓰며, 결정 시각은 분봉 i 의 끝(end_ts)이다.
조건이 "새로 성립한" 분봉에서만 후보를 만든다 (상승 에지). 같은 셋업은 cooldown 동안 다시 내지 않는다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.common.config import ConfigError, SetupParams
from mps.common.timeutil import KST

# 셋업 이름 (같은 분봉에 여러 후보가 있고 기대수익이 같을 때 이 순서로 고른다)
SETUP_NAMES: tuple[str, ...] = ("orb", "vwap_pullback", "flow_surge")

# 이벤트 한 건: features 의 행 위치, 종목, 날짜, 분봉 번호, 결정 시각(분봉 끝), 셋업 이름
EVENT_COLUMNS: list[str] = ["row", "symbol", "day", "bar_idx", "end_ts", "setup"]


def _rising_edge(condition: pd.Series, keys: list[pd.Series]) -> pd.Series:
    """조건이 "이번 분봉에 새로 참이 된" 곳만 True (직전 분봉은 거짓). 날짜가 바뀌면 직전은 거짓으로 본다."""
    previous = condition.groupby(keys, sort=False).shift(1, fill_value=False).astype(bool)
    return condition & ~previous


def setup_conditions(features: pd.DataFrame, sp: SetupParams) -> dict[str, pd.Series]:
    """셋업별 조건(bool Series, features 행 순서). 상승 에지·시간대·cooldown 적용 전."""
    setup_params = sp
    conditions: dict[str, pd.Series] = {}
    # 시가 범위 돌파(ORB): 종가가 시가 범위 상단 + (ATR × 최소 돌파 폭) 위로 올라섰다
    if setup_params.orb.get("enabled", False):
        min_break = float(setup_params.orb["min_break_atr"]) * features["atr"]
        conditions["orb"] = (features["or_high"].notna() & features["atr"].notna()
                             & (features["close"] > features["or_high"] + min_break))
    # VWAP 눌림목: 최근 수익률이 플러스(상승 추세), 종가는 VWAP 위, 저가가 VWAP 근처까지 내려왔다
    if setup_params.vwap_pullback.get("enabled", False):
        trend_column = f"ret_{int(setup_params.vwap_pullback['trend_window'])}"
        if trend_column not in features.columns:
            raise ConfigError(f"vwap_pullback.trend_window 에 맞는 수익률 피처가 없습니다: {trend_column} "
                              "(features.return_windows)")
        low_to_vwap_atr = (features["low"] - features["vwap"]) / features["atr"]
        conditions["vwap_pullback"] = ((features[trend_column] > 0) & (features["close"] > features["vwap"])
                                       & (low_to_vwap_atr <= float(setup_params.vwap_pullback["max_dist_atr"])))
    # 수급 급변: 최근 매수 주도 체결 비율과 매수 잔량 우위가 모두 기준을 넘었다 (틱·호가가 있어야 한다)
    if setup_params.flow_surge.get("enabled", False):
        flow_column = f"flow_{int(setup_params.flow_surge['flow_window'])}"
        if flow_column not in features.columns:
            raise ConfigError(f"flow_surge.flow_window 에 맞는 수급 피처가 없습니다: {flow_column} "
                              "(features.flow_windows)")
        conditions["flow_surge"] = ((features[flow_column] > float(setup_params.flow_surge["flow_threshold"]))
                                    & (features["book_imb"] > float(setup_params.flow_surge["book_threshold"])))
    # 피처가 NaN 인 곳(장 초반 등)은 조건 불성립으로 본다
    return {name: condition.fillna(False).astype(bool) for name, condition in conditions.items()}


def detect_setups(features: pd.DataFrame, sp: SetupParams) -> pd.DataFrame:
    """진입 후보 이벤트를 찾는다.

    입력: features (mps.features.features.compute_features 출력), sp (SetupParams)
    출력: EVENT_COLUMNS DataFrame. row 는 features 의 위치 인덱스. (end_ts, setup) 순으로 정렬
    """
    setup_params = sp
    rows = features.reset_index(drop=True)
    keys = [rows["symbol"], rows["day"]]
    # 결정 시각(분봉 끝)이 진입 시간대 안인지 (KST 벽시계로 비교)
    decision_wall_time = pd.to_datetime(rows["end_ts"], utc=True).dt.tz_convert(KST).dt.time
    in_entry_window = (decision_wall_time >= setup_params.entry_start) & (decision_wall_time <= setup_params.entry_end)
    cooldown_bars = int(setup_params.cooldown_minutes)

    events = []
    for name, condition in setup_conditions(rows, setup_params).items():
        candidates = _rising_edge(condition, keys) & in_entry_window
        # 같은 종목·같은 날, 같은 셋업은 cooldown 분 안에 다시 내지 않는다 (같은 움직임을 여러 번 세지 않게)
        last_event_bar: dict[tuple[str, object], int] = {}
        for row_number in np.flatnonzero(candidates.to_numpy()):
            symbol_day = (rows.at[row_number, "symbol"], rows.at[row_number, "day"])
            bar_number = int(rows.at[row_number, "bar_idx"])
            if symbol_day in last_event_bar and bar_number - last_event_bar[symbol_day] < cooldown_bars:
                continue
            last_event_bar[symbol_day] = bar_number
            events.append((int(row_number), symbol_day[0], symbol_day[1], bar_number,
                           int(rows.at[row_number, "end_ts"]), name))
    event_frame = pd.DataFrame(events, columns=EVENT_COLUMNS)
    if event_frame.empty:
        return event_frame
    # 시간 순 (같은 시각이면 셋업 이름 순)
    return event_frame.sort_values(["end_ts", "setup"], kind="stable").reset_index(drop=True)
