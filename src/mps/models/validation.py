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
      wf: 분할 설정 (WalkForward)
    출력: Fold 목록 (시간 순). 학습 이벤트가 min_train_events 미만인 분할은 뺀다
    """
    walk_forward = wf
    days = sorted(pd.Timestamp(day) for day in trading_days)
    # 분할은 "날짜" 기준이다: 같은 날의 모든 종목 표본은 항상 같은 쪽(학습 또는 검증)에 들어간다
    event_days = pd.to_datetime(events["day"]).to_numpy()
    label_end_ns = events["t_end"].to_numpy(np.int64)

    folds: list[Fold] = []
    # 첫 검증 구간은 학습 train_days + embargo 뒤에서 시작한다 (날짜 목록의 위치 번호)
    test_start = walk_forward.train_days + walk_forward.embargo_days
    fold_number = 0
    while test_start < len(days):
        test_end = min(test_start + walk_forward.test_days, len(days)) - 1
        # 학습 끝 = 검증 시작에서 embargo 만큼 앞
        train_end = test_start - walk_forward.embargo_days - 1
        # expanding: 학습 시작을 처음에 고정해 점점 늘린다 / 아니면 고정 길이 창
        train_begin = 0 if walk_forward.expanding else max(0, train_end - walk_forward.train_days + 1)
        train_range = (days[train_begin], days[train_end])
        test_range = (days[test_start], days[test_end])

        in_train = (event_days >= np.datetime64(train_range[0])) & (event_days <= np.datetime64(train_range[1]))
        in_test = (event_days >= np.datetime64(test_range[0])) & (event_days <= np.datetime64(test_range[1]))

        # purge: 학습 표본 중 라벨이 끝나는 시각(청산 시각)이 검증 구간(embargo 포함) 시작 이후인 것은 뺀다
        # (라벨이 검증 구간의 가격을 보고 정해진 표본으로 학습하면 검증 성적이 부풀려진다)
        embargo_start_day = days[train_end + 1] if walk_forward.embargo_days > 0 else test_range[0]
        in_train &= label_end_ns < _day_start_ns(embargo_start_day)

        train_idx, test_idx = np.flatnonzero(in_train), np.flatnonzero(in_test)
        # 학습 표본이 너무 적은 분할은 의미가 없어 건너뛴다
        if len(train_idx) >= walk_forward.min_train_events and len(test_idx) > 0:
            folds.append(Fold(fold_number, train_idx, test_idx, train_range, test_range))
            fold_number += 1
        test_start += walk_forward.step_days
    return folds


def _day_start_ns(day: pd.Timestamp) -> int:
    """거래일 day 의 00:00 KST (epoch ns). purge 경계로 쓴다."""
    return to_epoch_ns(kst(pd.Timestamp(day).date(), dt.time(0, 0)))
