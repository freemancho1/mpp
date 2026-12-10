"""종목별 투자자 매매동향 일별 저장소 (테이블 investor_daily). 2026-12-10 추가.

- 쓰는 곳: collect/investor.py (KIS FHPTJ04160001). 다시 받으면 교체하고 fetched_at 을 갱신한다
- 읽는 곳: 학습 모듈 (수급 피처). D일 값은 장 마감 뒤 확정되므로 D일 장중 판단에는 D-1일까지만 쓴다
- 외국인·기관계·개인 순매수는 컬럼으로, 그 밖의 투자자 순매수는 extra_json 으로 둔다
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from typing import Any

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db, now_db

# DataFrame 으로 주고받을 때의 컬럼. date 는 datetime.date, extra 는 dict
INVESTOR_COLUMNS: tuple[str, ...] = ("symbol", "date", "frgn_qty", "orgn_qty", "prsn_qty",
                                     "frgn_value", "orgn_value", "prsn_value", "extra")
_NUMBER_COLUMNS: tuple[str, ...] = INVESTOR_COLUMNS[2:-1]


class InvestorDailyRepository(Repository):
    """투자자 매매동향 CRUD + DataFrame 저장·조회."""

    table = "investor_daily"
    key_columns = ("symbol", "date")
    columns = (*INVESTOR_COLUMNS[:-1], "extra_json", "fetched_at")
    # 합칠 때: 나중에 받은 쪽을 쓴다 (잠정치가 나중에 확정치로 바뀔 수 있다)
    merge_update_when = "excluded.fetched_at > investor_daily.fetched_at"

    def upsert_frame(self, frame: pd.DataFrame) -> int:
        """INVESTOR_COLUMNS DataFrame 을 upsert 한다. 출력: 저장한 행 수."""
        fetched_at = now_db()
        records = [{
            "symbol": str(row.symbol), "date": date_to_db(row.date),
            **{column: int(getattr(row, column)) for column in _NUMBER_COLUMNS},
            "extra_json": json.dumps(row.extra, ensure_ascii=False, sort_keys=True), "fetched_at": fetched_at,
        } for row in frame.itertuples(index=False)]
        return self.upsert_many(records)

    def read_frame(self, symbols: Sequence[str] | None = None, start: dt.date | None = None,
                   end: dt.date | None = None) -> pd.DataFrame:
        """투자자 매매동향 조회 (양 끝 포함). 출력: INVESTOR_COLUMNS (extra 는 dict), symbol·date 순."""
        where: dict[str, Any] = {} if symbols is None else {"symbol": list(symbols)}
        clause, values = self._where_clause(where)
        for op, value in ((">=", start), ("<=", end)):
            if value is not None:
                clause = f"{clause} AND date {op} ?" if clause else f"WHERE date {op} ?"
                values.append(date_to_db(value))
        names = ", ".join((*INVESTOR_COLUMNS[:-1], "extra_json"))
        rows = self.db.query(f"SELECT {names} FROM {self.table} {clause} ORDER BY symbol, date", values)
        frame = pd.DataFrame([dict(row) for row in rows], columns=[*INVESTOR_COLUMNS[:-1], "extra_json"])
        frame["date"] = frame["date"].map(date_from_db)
        frame["extra"] = frame["extra_json"].map(json.loads)
        return frame.drop(columns=["extra_json"])

    def span(self) -> dict[str, Any]:
        """행 수, 종목 수, 첫날·끝날 (status 명령)."""
        row = self.db.query(f"SELECT COUNT(*) AS count, COUNT(DISTINCT symbol) AS symbols, MIN(date) AS first, "
                            f"MAX(date) AS last FROM {self.table}")[0]
        return dict(row)
