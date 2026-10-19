"""KST 시각 처리.

시스템의 모든 시각은 시간대 정보가 있는 KST(Asia/Seoul) datetime 으로 다룬다.
시간대 없는(naive) datetime 은 만들지도 받지도 않는다.
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

KST: ZoneInfo = ZoneInfo("Asia/Seoul")

_NS_PER_SECOND: int = 1_000_000_000


class NaiveDatetimeError(ValueError):
    """시간대 정보가 없는 datetime 이 들어왔을 때 발생한다."""


def now_kst() -> dt.datetime:
    """현재 시각을 KST aware datetime 으로 반환한다."""
    return dt.datetime.now(tz=KST)


def ensure_aware(value: dt.datetime) -> dt.datetime:
    """시간대 정보가 있는지 확인하고 그대로 반환한다. naive 면 NaiveDatetimeError."""
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise NaiveDatetimeError(f"시간대 정보가 없는 시각입니다: {value!r}")
    return value


def to_kst(value: dt.datetime) -> dt.datetime:
    """aware datetime 을 KST 로 변환한다. naive 면 NaiveDatetimeError (임의로 KST 로 가정하지 않는다)."""
    return ensure_aware(value).astimezone(KST)


def kst(date: dt.date, time: dt.time) -> dt.datetime:
    """KST 날짜와 벽시계 시각을 합쳐 aware datetime 을 만든다.

    입력: date, time (time 에 tzinfo 가 있으면 거부한다. 벽시계 시각만 받는다)
    출력: KST aware datetime
    """
    if time.tzinfo is not None:
        raise ValueError("time 은 시간대 없는 벽시계 시각이어야 합니다")
    return dt.datetime.combine(date, time, tzinfo=KST)


def kst_date(value: dt.datetime) -> dt.date:
    """aware datetime 의 KST 기준 날짜를 반환한다."""
    return to_kst(value).date()


def to_epoch_ns(value: dt.datetime) -> int:
    """aware datetime → UNIX epoch 나노초(int). 저장용 정수 타임스탬프."""
    v = ensure_aware(value)
    delta = v - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    return (delta.days * 86_400 + delta.seconds) * _NS_PER_SECOND + delta.microseconds * 1_000


def from_epoch_ns(ns: int) -> dt.datetime:
    """UNIX epoch 나노초 → KST aware datetime (마이크로초 미만은 버린다)."""
    seconds, rem = divmod(int(ns), _NS_PER_SECOND)
    base = dt.datetime.fromtimestamp(seconds, tz=KST)
    return base + dt.timedelta(microseconds=rem // 1_000)
