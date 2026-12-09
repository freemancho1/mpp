"""후보 방식: 데이터셋(후보 가능 결정 칸)에서 방식별로 학습·판단에 쓸 칸과 피처를 고른다.

- A: 규칙 신호(ORB 돌파·VWAP 눌림)가 켜진 칸. 같은 종목·날·같은 규칙은 cooldown 분 안에 다시 고르지 않는다
     피처: 기본 피처 + 규칙 신호 (어느 규칙인지 모델이 알게)
- B: 결정 시간 안의 솎음 간격 칸 전부. 피처: 기본 피처만
- C: B 와 같은 칸. 피처: 기본 피처 + 규칙 신호 (규칙이 쓸모 있으면 모델이 쓰고, 아니면 무시한다)
- 고르는 기준은 그 칸까지의 정보(신호 열, 칸 번호)뿐이라 미래 정보가 들어가지 않는다
- 파일·DB 를 읽거나 쓰지 않는다
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.train.features import SIGNAL_COLUMNS, feature_columns
from mps.train.settings import CandidateParams, Strategy

MODES: tuple[str, ...] = ("A", "B", "C")


def mode_features(mode: str, strategy: Strategy) -> list[str]:
    """방식별 모델 입력 피처 이름."""
    _check_mode(mode)
    return feature_columns(strategy, with_signals=mode in ("A", "C"))


def select_candidates(dataset: pd.DataFrame, mode: str, params: CandidateParams) -> pd.DataFrame:
    """방식별 후보 행 (입력 순서 유지, 인덱스 새로 매김)."""
    _check_mode(mode)
    if dataset.empty:
        return dataset.copy()
    dataset = dataset.reset_index(drop=True)
    if mode in ("B", "C"):
        return dataset[dataset["on_grid"].astype(bool)].reset_index(drop=True)
    keep = np.zeros(len(dataset), dtype=bool)
    ordered = dataset.sort_values(["symbol", "date", "slot"])
    for column in SIGNAL_COLUMNS:
        fired = ordered[ordered[column] > 0]
        keep[_cooldown(fired, params.signal_cooldown_minutes)] = True
    return dataset[keep].reset_index(drop=True)


def _cooldown(fired: pd.DataFrame, minutes: int) -> np.ndarray:
    """같은 종목·날에서 직전에 고른 칸보다 minutes 칸 이상 뒤인 신호 칸만 고른다. 출력: 원래 행 위치 배열."""
    chosen: list[int] = []
    last_key: tuple | None = None
    last_slot = -10**9
    positions = fired.index.to_numpy()
    for position, symbol, day, slot in zip(positions, fired["symbol"], fired["date"], fired["slot"]):
        key = (symbol, day)
        if key != last_key:
            last_key, last_slot = key, -10**9
        if slot - last_slot >= minutes:
            chosen.append(position)
            last_slot = slot
    return np.asarray(chosen, dtype=np.int64)


def _check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"후보 방식은 {MODES} 중 하나여야 합니다: {mode!r}")
