"""지수 일봉 저장소 (테이블 index_daily_bars). 2026-12-10 추가.

- 쓰는 곳: collect/index.py (KIS 업종기간별시세). 다시 받으면 교체하고 fetched_at 을 갱신한다
- 읽는 곳: 학습 모듈 (시장 흐름 일 단위 피처). D일 값은 장 마감 뒤 확정되므로 D일 장중 판단에는 D-1일까지만 쓴다
- 저장은 0.01포인트 정수, read_frame 은 포인트(float)로 돌려준다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db, now_db

# DataFrame 으로 주고받을 때의 컬럼. date 는 datetime.date, OHLC 는 0.01포인트 정수(저장) / 포인트(조회)
INDEX_DAILY_COLUMNS: tuple[str, ...] = ("index_code", "date", "open", "high", "low", "close", "volume", "value")
_PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


class IndexDailyBarRepository(Repository):
    """지수 일봉 CRUD + DataFrame 저장·조회."""

    table = "index_daily_bars"
    key_columns = ("index_code", "date")
    columns = (*INDEX_DAILY_COLUMNS, "fetched_at")
    # 합칠 때: 나중에 받은 쪽을 쓴다
    merge_update_when = "excluded.fetched_at > index_daily_bars.fetched_at"

    def upsert_frame(self, frame: pd.DataFrame) -> int:
        """지수 일봉 DataFrame(INDEX_DAILY_COLUMNS, OHLC 는 0.01포인트 정수)을 upsert 한다. 출력: 저장한 행 수."""
        fetched_at = now_db()
        records = [{
            "index_code": str(row.index_code), "date": date_to_db(row.date),
            "open": int(row.open), "high": int(row.high), "low": int(row.low), "close": int(row.close),
            "volume": int(row.volume), "value": int(row.value), "fetched_at": fetched_at,
        } for row in frame.itertuples(index=False)]
        return self.upsert_many(records)

    def read_frame(self, codes: Sequence[str] | None = None, start: dt.date | None = None,
                   end: dt.date | None = None) -> pd.DataFrame:
        """지수 일봉 조회 (양 끝 포함). 출력: INDEX_DAILY_COLUMNS, OHLC 는 포인트(float), index_code·date 순."""
        where: dict[str, Any] = {} if codes is None else {"index_code": list(codes)}
        clause, values = self._where_clause(where)
        for column, op, value in (("date", ">=", start), ("date", "<=", end)):
            if value is not None:
                clause = f"{clause} AND {column} {op} ?" if clause else f"WHERE {column} {op} ?"
                values.append(date_to_db(value))
        rows = self.db.query(f"SELECT {', '.join(INDEX_DAILY_COLUMNS)} FROM {self.table} {clause} "
                             "ORDER BY index_code, date", values)
        frame = pd.DataFrame([dict(row) for row in rows], columns=list(INDEX_DAILY_COLUMNS))
        frame["date"] = frame["date"].map(date_from_db)
        for column in _PRICE_COLUMNS:
            frame[column] = frame[column].astype(float) / 100
        return frame

    def span(self) -> list[dict[str, Any]]:
        """지수별 행 수와 첫날·끝날 (status 명령)."""
        rows = self.db.query(f"SELECT index_code, COUNT(*) AS count, MIN(date) AS first, MAX(date) AS last "
                             f"FROM {self.table} GROUP BY index_code ORDER BY index_code")
        return [dict(row) for row in rows]
