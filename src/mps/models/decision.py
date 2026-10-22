"""진입 승인 (메타 판단 결과 → 진입할 후보 하나 선택). 백테스트와 실시간 엔진이 함께 쓴다."""

from __future__ import annotations

import pandas as pd

from mps.common.config import EntryParams
from mps.models.setups import SETUP_NAMES


def approval_reason(p_win: float, exp_ret: float, entry: EntryParams) -> str:
    """후보 하나의 승인 판정 사유. "ok" 면 승인."""
    # 1) 비용 차감 후 기대수익률이 기준을 "넘어야" 한다 (같으면 거절. NaN 도 거절된다)
    if not exp_ret > entry.min_expected_return:
        return "low_expected_return"
    # 2) 승리 확률 하한 (0 이면 사실상 쓰지 않음)
    if p_win < entry.min_win_prob:
        return "low_win_prob"
    return "ok"


def choose_candidate(cands: pd.DataFrame, entry: EntryParams) -> int | None:
    """같은 분봉의 후보들(setup, p_win, exp_ret 컬럼) 중 진입할 행의 인덱스 라벨을 고른다.

    규칙: 승인된 후보 중 exp_ret 가 가장 큰 것. 같으면 SETUP_NAMES 순서가 앞선 것. 없으면 None.
    """
    if cands.empty:
        return None
    # 승인된 후보만 남긴다
    approved = cands[[approval_reason(p_win, exp_ret, entry) == "ok"
                      for p_win, exp_ret in zip(cands["p_win"], cands["exp_ret"])]]
    if approved.empty:
        return None
    # 기대수익률 큰 순, 같으면 셋업 이름 순서(SETUP_NAMES) 앞선 것. 모르는 셋업은 맨 뒤
    setup_rank = {name: rank for rank, name in enumerate(SETUP_NAMES)}
    ranked = approved.assign(_rank=approved["setup"].map(setup_rank).fillna(len(SETUP_NAMES)))
    ranked = ranked.sort_values(["exp_ret", "_rank"], ascending=[False, True], kind="stable")
    return ranked.index[0]
