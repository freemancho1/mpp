"""수집 결과 기록 저장소 (테이블 collect_log).

- 종목·날짜·데이터 종류마다 마지막 수집 결과(ok / empty / error)를 하나씩 남긴다 (다시 받으면 교체)
- 쓰임
  - 이어 받기: ok 인 것은 다시 받지 않는다
  - 빈 결과(상장 전, 거래정지, 조회 범위 밖)는 empty 로 남겨 다시 묻지 않는다
  - error 는 다음 실행에서 다시 시도한다
- dataset = minute: date 는 그 분봉 날짜 / daily·index_daily·investor: date 는 요청 기간의 끝 날짜
- index_daily 의 symbol 칸에는 지수 업종코드(0001 등)를 넣는다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any

from mps.store.base import Repository, date_from_db, date_to_db, now_db

DATASETS: tuple[str, ...] = ("minute", "daily", "index_daily", "investor")
STATUSES: tuple[str, ...] = ("ok", "empty", "error")
# 상태의 좋은 정도 (DB 합치기 규칙용 SQL 식, {} 에 테이블 이름)
_RANK: str = "(CASE {}.status WHEN 'ok' THEN 2 WHEN 'empty' THEN 1 ELSE 0 END)"


class CollectLogRepository(Repository):
    """수집 기록 CRUD + 이어 받기용 조회."""

    table = "collect_log"
    key_columns = ("dataset", "symbol", "date")
    columns = ("dataset", "symbol", "date", "status", "rows", "message", "checked_at")
    # 합칠 때: ok > empty > error 순으로 더 나은 결과를 쓰고, 같으면 나중 기록을 쓴다
    # 한쪽 PC 가 받은 분봉(ok)을 다른 쪽의 오류(error) 기록이 덮어 다시 받게 되는 일을 막는다
    merge_update_when = (f"{_RANK.format('excluded')} > {_RANK.format('collect_log')} OR "
                         f"({_RANK.format('excluded')} = {_RANK.format('collect_log')} "
                         f"AND excluded.checked_at > collect_log.checked_at)")

    def record(self, dataset: str, symbol: str, day: dt.date, status: str, rows: int = 0, message: str = "") -> None:
        """결과 한 건을 남긴다 (같은 키가 있으면 교체)."""
        if dataset not in DATASETS or status not in STATUSES:
            raise ValueError(f"dataset/status 값이 잘못되었습니다: {dataset!r}, {status!r}")
        self.upsert_many([{"dataset": dataset, "symbol": symbol, "date": date_to_db(day), "status": status,
                           "rows": int(rows), "message": message[:500], "checked_at": now_db()}])

    def keys(self, dataset: str, statuses: Iterable[str]) -> set[tuple[str, dt.date]]:
        """주어진 상태인 (종목, 날짜) 집합."""
        rows = self.list({"dataset": dataset, "status": list(statuses)})
        return {(row["symbol"], date_from_db(row["date"])) for row in rows}

    def latest_ok_date(self, dataset: str, symbol: str) -> dt.date | None:
        """그 종목의 ok/empty 기록 중 가장 늦은 날짜. 없으면 None (일봉 이어 받기)."""
        value = self.db.query_value(
            "SELECT MAX(date) FROM collect_log WHERE dataset = ? AND symbol = ? AND status IN ('ok', 'empty')",
            [dataset, symbol])
        return None if value is None else date_from_db(value)

    def summary(self, dataset: str) -> list[dict[str, Any]]:
        """상태별 건수 (status 명령)."""
        rows = self.db.query("SELECT status, COUNT(*) AS count FROM collect_log WHERE dataset = ? "
                             "GROUP BY status ORDER BY status", [dataset])
        return [dict(row) for row in rows]

    def recent_errors(self, dataset: str, limit: int = 10) -> list[dict[str, Any]]:
        """최근 오류 기록 (status 명령)."""
        return self.list({"dataset": dataset, "status": "error"}, order_by=["-checked_at"], limit=limit)
