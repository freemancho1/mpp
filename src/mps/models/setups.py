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

SETUP_NAMES: tuple[str, ...] = ("orb", "vwap_pullback", "flow_surge")

EVENT_COLUMNS: list[str] = ["row", "symbol", "day", "bar_idx", "end_ts", "setup"]


def _rising(cond: pd.Series, keys: list[pd.Series]) -> pd.Series:
    prev = cond.groupby(keys, sort=False).shift(1, fill_value=False).astype(bool)
    return cond & ~prev


def setup_conditions(features: pd.DataFrame, sp: SetupParams) -> dict[str, pd.Series]:
    """셋업별 조건(bool Series, features 행 순서). 상승 에지·시간대·cooldown 적용 전."""
    f = features
    out: dict[str, pd.Series] = {}
    if sp.orb.get("enabled", False):
        out["orb"] = (f["or_high"].notna() & f["atr"].notna()
                      & (f["close"] > f["or_high"] + float(sp.orb["min_break_atr"]) * f["atr"]))
    if sp.vwap_pullback.get("enabled", False):
        col = f"ret_{int(sp.vwap_pullback['trend_window'])}"
        if col not in f.columns:
            raise ConfigError(f"vwap_pullback.trend_window 에 맞는 수익률 피처가 없습니다: {col} (features.return_windows)")
        dist = (f["low"] - f["vwap"]) / f["atr"]
        out["vwap_pullback"] = ((f[col] > 0) & (f["close"] > f["vwap"])
                                & (dist <= float(sp.vwap_pullback["max_dist_atr"])))
    if sp.flow_surge.get("enabled", False):
        col = f"flow_{int(sp.flow_surge['flow_window'])}"
        if col not in f.columns:
            raise ConfigError(f"flow_surge.flow_window 에 맞는 수급 피처가 없습니다: {col} (features.flow_windows)")
        out["flow_surge"] = ((f[col] > float(sp.flow_surge["flow_threshold"]))
                             & (f["book_imb"] > float(sp.flow_surge["book_threshold"])))
    return {k: v.fillna(False).astype(bool) for k, v in out.items()}


def detect_setups(features: pd.DataFrame, sp: SetupParams) -> pd.DataFrame:
    """진입 후보 이벤트를 찾는다.

    입력: features (mps.features.features.compute_features 출력), sp
    출력: EVENT_COLUMNS DataFrame. row 는 features 의 위치 인덱스. (end_ts, setup) 순으로 정렬
    """
    f = features.reset_index(drop=True)
    keys = [f["symbol"], f["day"]]
    wall = pd.to_datetime(f["end_ts"], utc=True).dt.tz_convert(KST).dt.time
    in_window = (wall >= sp.entry_start) & (wall <= sp.entry_end)
    cooldown = int(sp.cooldown_minutes)

    rows = []
    for name, cond in setup_conditions(f, sp).items():
        hit = _rising(cond, keys) & in_window
        idx = np.flatnonzero(hit.to_numpy())
        last: dict[tuple[str, object], int] = {}
        for r in idx:
            key = (f.at[r, "symbol"], f.at[r, "day"])
            b = int(f.at[r, "bar_idx"])
            if key in last and b - last[key] < cooldown:
                continue
            last[key] = b
            rows.append((int(r), key[0], key[1], b, int(f.at[r, "end_ts"]), name))
    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    if ev.empty:
        return ev
    return ev.sort_values(["end_ts", "setup"], kind="stable").reset_index(drop=True)
