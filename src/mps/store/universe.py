"""월별 학습 종목군 저장소 (테이블 universe_members).

- 쓰는 곳: collect/universe.py. 같은 달을 다시 계산하면 그 달 전체를 교체한다
  (계산 결과라서 일봉만 있으면 언제든 다시 만들 수 있다. 수집 원본인 일봉·분봉은 교체하지 않고 upsert 만 한다)
- 읽는 곳: 학습 모듈 (그 달에 어떤 종목이 학습 대상이었는지)
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db

# DataFrame 으로 주고받을 때의 컬럼
MEMBER_COLUMNS: tuple[str, ...] = ("month_start", "symbol", "rank", "avg_value", "last_close")


class UniverseRepository(Repository):
    """월별 종목군 CRUD + 달 단위 교체."""

    table = "universe_members"
    key_columns = ("month_start", "symbol")
    columns = MEMBER_COLUMNS

    def replace_month(self, month_start: dt.date, members: pd.DataFrame) -> int:
        """그 달 종목군을 members 로 교체한다 (한 트랜잭션).

        입력: month_start (그 달 첫 거래일), members (symbol, rank, avg_value, last_close)
        출력: 저장한 행 수
        """
        day = date_to_db(month_start)
        records = [{"month_start": day, "symbol": str(row.symbol), "rank": int(row.rank),
                    "avg_value": int(row.avg_value), "last_close": int(row.last_close)}
                   for row in members.itertuples(index=False)]
        with self.db.transaction():
            self.db.execute("DELETE FROM universe_members WHERE month_start = ?", [day])
            self.upsert_many(records)
        return len(records)

    def months(self) -> list[dt.date]:
        """종목군이 저장된 달(첫 거래일) 목록."""
        rows = self.db.query("SELECT DISTINCT month_start FROM universe_members ORDER BY month_start")
        return [date_from_db(row["month_start"]) for row in rows]

    def members(self, month_start: dt.date) -> pd.DataFrame:
        """그 달 종목군 (순위 순). 컬럼: MEMBER_COLUMNS, month_start 는 date."""
        rows = self.list({"month_start": date_to_db(month_start)}, order_by=["rank"])
        frame = pd.DataFrame(rows, columns=list(MEMBER_COLUMNS))
        frame["month_start"] = frame["month_start"].map(date_from_db)
        return frame

    def union_symbols(self) -> list[str]:
        """모든 달 종목군의 합집합 (종목코드 순)."""
        rows = self.db.query("SELECT DISTINCT symbol FROM universe_members ORDER BY symbol")
        return [row["symbol"] for row in rows]
