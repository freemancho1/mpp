"""시간 순서 워크포워드 분할 (확장형) + 최종 시험 구간.

- 거래일 목록만 다룬다. 파일·DB 를 읽거나 쓰지 않는다
- 마지막 holdout_days 거래일은 최종 시험 구간이다. 방식 비교(run)에서는 어느 분할에도 넣지 않는다
  (여러 방식·설정을 시험하며 우연히 잘 나온 것을 고르는 함정을 막는다. 방식을 고른 뒤 한 번만 쓴다)
- 분할 k: 학습 = 처음 ~ (시험 시작 − embargo − 1), 시험 = 그다음 test_days 거래일
  - 당일 청산이라 라벨이 그날 안에서 끝난다. embargo 1일이면 학습 라벨과 시험 구간이 겹치지 않는다
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from mps.train.settings import WalkForwardParams


@dataclass(frozen=True)
class Fold:
    """분할 하나. 날짜는 오름차순, 양 끝 포함."""

    index: int
    train_days: tuple[dt.date, ...]
    test_days: tuple[dt.date, ...]


def holdout_days(days: list[dt.date], params: WalkForwardParams) -> list[dt.date]:
    """최종 시험 구간 거래일 (마지막 holdout_days 일)."""
    ordered = sorted(set(days))
    return ordered[-params.holdout_days:] if params.holdout_days > 0 else []


def walk_forward(days: list[dt.date], params: WalkForwardParams) -> list[Fold]:
    """최종 시험 구간을 뺀 거래일로 분할을 만든다. 학습 일수가 min_train_days 에 못 미치면 빈 목록."""
    ordered = sorted(set(days))
    usable = ordered[:-params.holdout_days] if params.holdout_days > 0 else ordered
    folds: list[Fold] = []
    test_start = params.min_train_days + params.embargo_days
    while test_start < len(usable):
        train_end = test_start - params.embargo_days      # 학습은 이 위치 앞까지
        test = usable[test_start:test_start + params.test_days]
        folds.append(Fold(len(folds), tuple(usable[:train_end]), tuple(test)))
        test_start += params.test_days
    return folds
