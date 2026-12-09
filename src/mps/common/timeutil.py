"""KST 시각 처리.

- 시스템의 모든 시각은 시간대 정보가 있는 KST(Asia/Seoul) datetime 으로 다룬다
- 시간대 없는(naive) datetime 은 만들지도 받지도 않는다. 들어오면 NaiveDatetimeError
- DB 저장값(epoch 나노초 정수) 변환도 여기서 제공한다. 저장소 계층(store/base.py)이 이 함수들을 쓴다
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

# 한국 표준시. 서머타임이 없어 UTC+9 고정이지만, 고정 오프셋 대신 IANA 시간대를 쓴다
KST: ZoneInfo = ZoneInfo("Asia/Seoul")

_NS_PER_SECOND: int = 1_000_000_000
_NS_PER_MICROSECOND: int = 1_000
_UNIX_EPOCH: dt.datetime = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_SECOND_PER_DAY: int = 60 * 60 * 24


class NaiveDatetimeError(ValueError):
    """시간대 정보가 없는 datetime 이 들어왔을 때 발생한다."""


def now_kst() -> dt.datetime:
    """현재 시각 (KST aware datetime)."""
    return dt.datetime.now(tz=KST)


def ensure_aware(value: dt.datetime) -> dt.datetime:
    """시간대 정보가 있는지 확인하고 그대로 돌려준다. naive 면 NaiveDatetimeError."""
    # tzinfo 가 있어도 utcoffset 이 None 이면 실제로는 시간대를 모르는 값이다
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise NaiveDatetimeError(f"시간대 정보가 없는 시각입니다: {value!r}")
    return value


def to_kst(value: dt.datetime) -> dt.datetime:
    """aware datetime → KST. naive 면 NaiveDatetimeError (임의로 KST 라고 가정하지 않는다)."""
    return ensure_aware(value).astimezone(KST)


def kst(date: dt.date, time: dt.time) -> dt.datetime:
    """KST 날짜 + 벽시계 시각 → KST aware datetime.

    입력: date, time (시간대 없는 벽시계 시각. time 에 tzinfo 가 있으면 ValueError)
    출력: KST aware datetime
    """
    # time 에 다른 시간대가 붙어 있으면 "몇 시"의 뜻이 바뀌므로 받지 않는다
    if time.tzinfo is not None:
        raise ValueError("time 은 시간대 없는 벽시계 시각이어야 합니다")
    return dt.datetime.combine(date, time, tzinfo=KST)


def kst_date(value: dt.datetime) -> dt.date:
    """aware datetime 의 KST 기준 날짜."""
    return to_kst(value).date()


def to_epoch_ns(value: dt.datetime) -> int:
    """aware datetime → UNIX epoch 나노초(int). DB 저장용 정수 타임스탬프."""
    aware = ensure_aware(value)
    delta = aware - _UNIX_EPOCH
    # float 를 거치지 않고 정수로만 계산해 반올림 오차가 생기지 않게 한다
    
    whole_seconds = delta.days * 86_400 + delta.seconds
    return whole_seconds * _NS_PER_SECOND + delta.microseconds * _NS_PER_MICROSECOND


def from_epoch_ns(ns: int) -> dt.datetime:
    """UNIX epoch 나노초 → KST aware datetime (마이크로초 미만은 버린다)."""
    whole_seconds, remainder_ns = divmod(int(ns), _NS_PER_SECOND)
    base = dt.datetime.fromtimestamp(whole_seconds, tz=KST)
    # datetime 은 마이크로초까지만 담으므로 나머지 나노초는 마이크로초로 내려 붙인다
    return base + dt.timedelta(microseconds=remainder_ns // _NS_PER_MICROSECOND)
