"""분봉 가격 기준 변경일(분할 등) 탐지와 전일 기반 피처 가림 테스트."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.features.adjust import PREV_DAY_COLUMNS, affected_rows, basis_breaks, mask_prev_day_features

DAYS = pd.bdate_range("2026-03-02", periods=8)


def _daily(closes: list[int], symbol: str = "A00001") -> pd.DataFrame:
    return pd.DataFrame({"symbol": symbol, "day": DAYS[:len(closes)], "close": closes})


def test_split_day_detected_and_small_noise_ignored() -> None:
    # 5번째 날 1:5 분할: 분봉 원 가격이 50,000 → 10,000 근처, 수정주가는 처음부터 10,000 기준
    raw = _daily([50000, 51000, 50500, 50000, 10100, 10200, 10000, 10050])
    adj = raw.assign(adj_close=[10000, 10200, 10100, 10000, 10100, 10200, 10000, 10050]).drop(columns="close")
    adj.loc[2, "adj_close"] = 10101  # 반올림 차이 (0.5% 이내)
    b = basis_breaks(raw, adj, tolerance=0.005)
    assert list(b["day"]) == [DAYS[4]] and abs(b["ratio_change"].iloc[0] - 5.0) < 0.01


def test_no_break_when_unadjusted_equals_adjusted() -> None:
    raw = _daily([100, 101, 99])
    assert basis_breaks(raw, raw.rename(columns={"close": "adj_close"}), 0.005).empty


def test_affected_window_counts_symbol_trading_days() -> None:
    breaks = pd.DataFrame({"symbol": ["A00001"], "day": [DAYS[4]], "ratio_change": [5.0]})
    sd = pd.concat([_daily([1] * 8), _daily([1] * 8, "B00002")])
    hit = affected_rows(breaks, sd, window=3)
    assert list(hit["day"]) == list(DAYS[4:7]) and set(hit["symbol"]) == {"A00001"}


def test_mask_only_prev_day_columns_of_affected_rows() -> None:
    f = pd.DataFrame({"symbol": ["A00001", "A00001", "B00002"], "day": [DAYS[3], DAYS[4], DAYS[4]],
                      "ret_5": [0.1, 0.2, 0.3], **{c: [1.0, 1.0, 1.0] for c in PREV_DAY_COLUMNS}})
    out = mask_prev_day_features(f, pd.DataFrame({"symbol": ["A00001"], "day": [DAYS[4]]}))
    assert out.loc[1, list(PREV_DAY_COLUMNS)].isna().all()
    assert not out.loc[[0, 2], list(PREV_DAY_COLUMNS)].isna().any().any()
    assert out["ret_5"].tolist() == [0.1, 0.2, 0.3] and not np.isnan(f.loc[1, "gap"])  # 원본 그대로
