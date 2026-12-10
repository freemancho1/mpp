"""다른 PC 에서 수집한 DB 파일을 이 DB 에 합친다 (collect.py merge). 2026-12-10 결정.

- 쓰임: 집 PC(WSL)에서 주말에 분봉을 백필하고, 그 DB 사본을 회사 PC DB 에 합친다
- 합치는 테이블 (수집 원본과 그 기록만, 키 기준 upsert, 지우지 않는다)
  - instruments  : 나중에 받은 마스터가 이긴다
  - daily_bars   : 나중에 받은 일봉이 이긴다 (fetched_at)
  - minute_bars  : 이미 있는 봉은 그대로, 없는 봉만 추가
  - index_daily_bars, investor_daily : 나중에 받은 쪽이 이긴다 (fetched_at)
  - collect_log  : ok > empty > error, 같으면 나중 기록
- 합치지 않는 테이블
  - collect_targets, universe_members: 이 PC 의 설정과 일봉에서 다시 계산한다 (routine 의 universe 단계)
  - train_runs, backtest_trades: 학습은 이 PC 에서만 한다
- 원본 DB 는 읽기만 한다
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from mps.store import Store
from mps.store.base import Repository

log = logging.getLogger(__name__)

# ATTACH 할 때 원본 DB 에 붙이는 이름
SOURCE_SCHEMA: str = "src"
# 분봉을 몇 거래일씩 한 트랜잭션으로 합칠지 (한 번에 수천만 행을 쓰면 트랜잭션과 WAL 이 너무 커진다)
MINUTE_DAYS_PER_CHUNK: int = 5


@dataclass
class MergePreview:
    """합치기 전 원본 DB 요약 (--dry-run). 행 수는 원본 기준."""

    source_rows: dict[str, int] = field(default_factory=dict)
    minute_days: tuple[str, str] | None = None     # 원본 분봉 첫날·끝날
    new_minute_ok: int = 0                         # 이 DB 에 ok 가 없는데 원본에 ok 인 분봉 종목·날짜 수


def _merge_repositories(store: Store) -> list[Repository]:
    """합칠 저장소 (순서대로). minute_bars 는 날짜별로 따로 합친다."""
    return [store.instruments, store.daily_bars, store.index_daily_bars, store.investor_daily, store.collect_log]


def preview_merge(store: Store, source: Path | str) -> MergePreview:
    """원본 DB 를 붙여 무엇이 들어올지 센다. 이 DB 에는 쓰지 않는다."""
    preview = MergePreview()
    with store.db.attached(source, SOURCE_SCHEMA):
        for repo in [*_merge_repositories(store), store.minute_bars]:
            preview.source_rows[repo.table] = int(
                store.db.query_value(f"SELECT COUNT(*) FROM {SOURCE_SCHEMA}.{repo.table}"))
        row = store.db.query(f"SELECT MIN(date) AS first, MAX(date) AS last FROM {SOURCE_SCHEMA}.minute_bars")[0]
        if row["first"] is not None:
            preview.minute_days = (row["first"], row["last"])
        preview.new_minute_ok = int(store.db.query_value(
            f"SELECT COUNT(*) FROM {SOURCE_SCHEMA}.collect_log AS s "
            "WHERE s.dataset = 'minute' AND s.status = 'ok' AND NOT EXISTS ("
            "SELECT 1 FROM main.collect_log AS m WHERE m.dataset = s.dataset AND m.symbol = s.symbol "
            "AND m.date = s.date AND m.status = 'ok')"))
    return preview


def merge_collected(store: Store, source: Path | str) -> dict[str, int]:
    """원본 DB 의 수집 원본과 기록을 이 DB 에 합친다.

    입력: store (이 PC 의 DB), source (다른 PC 에서 가져온 DB 파일)
    출력: 테이블별 추가하거나 바꾼 행 수
    예외: StoreError (파일 없음, 같은 파일, 스키마 버전을 다룰 수 없음)
    - 분봉을 먼저, 수집 기록을 나중에 합친다. 중간에 멈춰도 "기록은 ok 인데 봉이 없는" 상태가 생기지 않게 한다
    """
    counts: dict[str, int] = {}
    with store.db.attached(source, SOURCE_SCHEMA):
        days = [row["date"] for row in store.db.query(
            f"SELECT DISTINCT date FROM {SOURCE_SCHEMA}.minute_bars ORDER BY date")]
        merged = 0
        for index in range(0, len(days), MINUTE_DAYS_PER_CHUNK):
            chunk = days[index:index + MINUTE_DAYS_PER_CHUNK]
            merged += store.minute_bars.merge_from(SOURCE_SCHEMA, {"date": chunk})
            log.info("merge: 분봉 %s~%s 까지 (%d/%d일), 추가 %d행", chunk[0], chunk[-1],
                     min(index + MINUTE_DAYS_PER_CHUNK, len(days)), len(days), merged)
        counts[store.minute_bars.table] = merged
        for repo in _merge_repositories(store):
            counts[repo.table] = repo.merge_from(SOURCE_SCHEMA)
            log.info("merge: %s 추가·갱신 %d행", repo.table, counts[repo.table])
    return counts


__all__ = ["MINUTE_DAYS_PER_CHUNK", "SOURCE_SCHEMA", "MergePreview", "merge_collected", "preview_merge"]
