"""진입 승인 (메타 판단 결과 → 진입할 후보 하나 선택). 백테스트와 실시간 엔진이 함께 쓴다."""

from __future__ import annotations

import pandas as pd

from mps.common.config import EntryParams
from mps.models.setups import SETUP_NAMES


def approval_reason(p_win: float, exp_ret: float, entry: EntryParams) -> str:
    """후보 하나의 승인 판정 사유. "ok" 면 승인."""
    if not exp_ret > entry.min_expected_return:
        return "low_expected_return"
    if p_win < entry.min_win_prob:
        return "low_win_prob"
    return "ok"


def choose_candidate(cands: pd.DataFrame, entry: EntryParams) -> int | None:
    """같은 분봉의 후보들(setup, p_win, exp_ret 컬럼) 중 진입할 행의 인덱스 라벨을 고른다.

    규칙: 승인된 후보 중 exp_ret 가 가장 큰 것. 같으면 SETUP_NAMES 순서가 앞선 것. 없으면 None.
    """
    if cands.empty:
        return None
    ok = cands[[approval_reason(p, e, entry) == "ok" for p, e in zip(cands["p_win"], cands["exp_ret"])]]
    if ok.empty:
        return None
    order = ok.assign(_rank=ok["setup"].map({n: i for i, n in enumerate(SETUP_NAMES)}).fillna(len(SETUP_NAMES)))
    order = order.sort_values(["exp_ret", "_rank"], ascending=[False, True], kind="stable")
    return order.index[0]
