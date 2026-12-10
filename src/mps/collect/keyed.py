"""키(종목·지수)마다 기간 데이터를 받아 저장하는 공통 흐름: 일봉·지수 일봉·투자자 매매동향이 같이 쓴다.

- 이어 받기: collect_log(dataset) 에 그 끝 날짜 이후까지 ok/empty 로 남은 키는 건너뛴다
- 키마다 받은 즉시 저장 + 기록을 한 트랜잭션으로 한다 (끊겨도 받은 키는 완료 상태)
- 멈추는 경우: 호출 한도 초과 지속, 네트워크 끊김, 키 오류 연속 max_consecutive_errors 회
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Callable, Sequence

import pandas as pd

from mps.collect.quotes import QuoteFormatError
from mps.collect.runtime import STOP_ERRORS, STOP_NETWORK, STOP_RATE_LIMIT, CollectResult
from mps.kis.rest import KisApiError, KisRateLimitError, KisRestClient
from mps.store import Store

log = logging.getLogger(__name__)


def plan_keyed(store: Store, dataset: str, keys: Sequence[str], end: dt.date) -> list[str]:
    """아직 end 까지 받지 않은 키 (순서 유지). error 는 다시 시도한다."""
    pending: list[str] = []
    for key in keys:
        latest = store.collect_log.latest_ok_date(dataset, key)
        if latest is None or latest < end:
            pending.append(key)
    return pending


def run_keyed(client: KisRestClient, store: Store, dataset: str, keys: Sequence[str], end: dt.date,
              fetch: Callable[[str], pd.DataFrame], save: Callable[[pd.DataFrame], object],
              max_consecutive_errors: int, label: str, progress_every: int = 50,
              on_progress: Callable[[str], None] | None = None) -> CollectResult:
    """keys 를 차례로 fetch(key) 로 받아 save(frame) 로 저장하고 collect_log(dataset, key, end) 에 남긴다.

    출력: CollectResult (saved = 데이터가 있던 키 수, empty = 없던 키 수)
    """
    result = CollectResult()
    calls_before = client.calls
    consecutive_errors = 0
    for index, key in enumerate(keys, start=1):
        try:
            frame = fetch(key)
        except KisRateLimitError:
            result.stopped = STOP_RATE_LIMIT
            break
        except (KisApiError, QuoteFormatError) as e:
            # 네트워크가 끊긴 것은 이 키 문제가 아니므로 멈추고 나중에 이어 받는다
            if isinstance(e, KisApiError) and e.code == "network":
                result.stopped = STOP_NETWORK
                break
            result.add_error(f"{key}: {e}")
            store.collect_log.record(dataset, key, end, "error", message=str(e))
            consecutive_errors += 1
            log.warning("%s %s 실패: %s", label, key, e)
            if consecutive_errors >= max_consecutive_errors:
                result.stopped = STOP_ERRORS
                break
            continue
        consecutive_errors = 0
        # 저장과 수집 기록을 한 트랜잭션으로: 둘 중 하나만 남는 일이 없게
        with store.db.transaction():
            save(frame)
            store.collect_log.record(dataset, key, end, "ok" if len(frame) else "empty", rows=len(frame))
        if len(frame):
            result.saved += 1
        else:
            result.empty += 1
        if progress_every and index % progress_every == 0:
            message = (f"{label} 진행 {index}/{len(keys)}, 저장 {result.saved}, 빈 결과 {result.empty}, "
                       f"오류 {result.errors}, 호출 {client.calls - calls_before}")
            log.info(message)
            if on_progress:
                on_progress(message)
    result.calls = client.calls - calls_before
    return result
