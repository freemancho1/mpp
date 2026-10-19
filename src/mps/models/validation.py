"""시간순 워크포워드 분할과 purge/embargo.

- 분할은 거래일 단위다. 학습 구간은 항상 검증 구간보다 앞선다
- embargo: 학습 끝과 검증 시작 사이에 embargo_days 거래일을 비운다
- purge: 학습 이벤트 중 라벨 구간 [end_ts, t_end] 이 검증 구간(embargo 포함)과 겹치는 것을 뺀다
  (데이트레이딩 라벨은 당일 안에서 끝나지만, 설정이 바뀌어도 안전하게 일반 규칙으로 검사한다)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mps.common.config import WalkForward
from mps.common.timeutil import kst, to_epoch_ns


@dataclass(frozen=True)
class Fold:
    """한 분할. 인덱스는 이벤트 데이터셋의 위치 인덱스. 날짜는 거래일(Timestamp)."""

    number: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_days: tuple[pd.Timestamp, pd.Timestamp]
    test_days: tuple[pd.Timestamp, pd.Timestamp]


def walk_forward_folds(events: pd.DataFrame, trading_days: list[pd.Timestamp], wf: WalkForward) -> list[Fold]:
    """이벤트 데이터셋을 워크포워드 분할한다.

    입력
      events: day(Timestamp), end_ts(ns), t_end(ns) 컬럼이 있는 이벤트 데이터셋
      trading_days: 데이터 전체 거래일 목록 (오름차순). 이벤트가 없는 날도 포함한다
      wf: 분할 설정
    출력: Fold 목록 (시간 순). 학습 이벤트가 min_train_events 미만인 분할은 뺀다
    """
    days = sorted(pd.Timestamp(d) for d in trading_days)
    ev_day = pd.to_datetime(events["day"]).to_numpy()
    t_end = events["t_end"].to_numpy(np.int64)

    folds: list[Fold] = []
    test_start = wf.train_days + wf.embargo_days
    k = 0
    while test_start < len(days):
        test_end = min(test_start + wf.test_days, len(days)) - 1
        train_end = test_start - wf.embargo_days - 1
        train_begin = 0 if wf.expanding else max(0, train_end - wf.train_days + 1)
        tr_days = (days[train_begin], days[train_end])
        te_days = (days[test_start], days[test_end])

        in_train = (ev_day >= np.datetime64(tr_days[0])) & (ev_day <= np.datetime64(tr_days[1]))
        in_test = (ev_day >= np.datetime64(te_days[0])) & (ev_day <= np.datetime64(te_days[1]))

        # purge: 검증 구간(embargo 포함) 시작 이후까지 이어지는 학습 라벨 제거
        embargo_start_day = days[train_end + 1] if wf.embargo_days > 0 else te_days[0]
        in_train &= t_end < _day_start_ns(embargo_start_day)

        tr_idx, te_idx = np.flatnonzero(in_train), np.flatnonzero(in_test)
        if len(tr_idx) >= wf.min_train_events and len(te_idx) > 0:
            folds.append(Fold(k, tr_idx, te_idx, tr_days, te_days))
            k += 1
        test_start += wf.step_days
    return folds


def _day_start_ns(day: pd.Timestamp) -> int:
    """거래일 day 의 00:00 KST (epoch ns). purge 경계로 쓴다."""
    return to_epoch_ns(kst(pd.Timestamp(day).date(), dt.time(0, 0)))
