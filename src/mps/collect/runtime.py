"""수집 실행 공통: 실행 결과 형식, 장중 blackout 판정, 데이터가 다 나온 마지막 날짜.

일봉·분봉 수집이 같은 규칙으로 멈추고 같은 형식으로 결과를 알리게 하려고 한곳에 모았다.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from mps.common.timeutil import kst, to_kst

# 멈춘 이유
STOP_DONE: str = "done"            # 할 일을 다 했다
STOP_BLACKOUT: str = "blackout"    # 장중 시간대에 들어섰다 (분봉)
STOP_RATE_LIMIT: str = "rate_limit"  # 호출 한도 초과가 재시도 뒤에도 계속됐다
STOP_NETWORK: str = "network"      # 네트워크가 끊겼다
STOP_ERRORS: str = "errors"        # 종목 오류가 연속으로 너무 많았다

# --keep-going 이 기다렸다가 다시 시도할 멈춤 이유 (나머지는 사람이 봐야 한다)
RETRYABLE_STOPS: frozenset[str] = frozenset({STOP_BLACKOUT, STOP_RATE_LIMIT, STOP_NETWORK})


@dataclass
class CollectResult:
    """수집 실행 한 번의 결과. 멈춰도 저장한 것은 완료 상태라 다시 실행하면 이어 받는다."""

    saved: int = 0          # 저장한 (종목·날짜) 또는 (종목) 수
    empty: int = 0          # 데이터가 없던 수
    errors: int = 0         # 종목 오류 수 (collect_log 에 error 로 남는다)
    calls: int = 0          # 이번 실행의 KIS 호출 수
    stopped: str = STOP_DONE
    error_samples: list[str] = field(default_factory=list)

    def add_error(self, text: str, keep: int = 20) -> None:
        """오류 건수를 늘리고 앞의 keep 개만 예시로 남긴다 (로그가 너무 길어지지 않게)."""
        self.errors += 1
        if len(self.error_samples) < keep:
            self.error_samples.append(text)


def in_blackout(now: dt.datetime, start: dt.time, end: dt.time) -> bool:
    """평일 start~end (KST) 이면 True. 주말은 False.

    휴장 평일도 True 로 본다 (휴장일 목록이 틀려도 장중에 KIS 를 쓰지 않는 쪽이 안전하다).
    """
    local = to_kst(now)
    return local.weekday() < 5 and start <= local.time() < end


def seconds_until(now: dt.datetime, wall_time: dt.time) -> float:
    """오늘 wall_time (KST) 까지 남은 초. 이미 지났으면 0."""
    local = to_kst(now)
    return max(0.0, (kst(local.date(), wall_time) - local).total_seconds())


def last_complete_day(now: dt.datetime, ready_time: dt.time) -> dt.date:
    """데이터가 다 나온 마지막 날짜 (거래일인지는 따로 거른다).

    오늘 ready_time(예: 15:40) 이후면 오늘, 아니면 어제. 장이 끝나기 전 오늘 데이터는 반쪽이라 받지 않는다.
    """
    local = to_kst(now)
    return local.date() if local.time() >= ready_time else local.date() - dt.timedelta(days=1)
