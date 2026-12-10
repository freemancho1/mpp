"""일봉 저장소 (테이블 daily_bars).

- 쓰는 곳: collect/daily.py. 수정주가는 나중에 바뀔 수 있어 다시 받으면 교체(upsert)하고 fetched_at 을 갱신한다
- 읽는 곳: collect/universe.py (월별 거래대금 순위), 학습 모듈 (일 단위 피처)
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db, now_db

# DataFrame 으로 주고받을 때의 컬럼 (fetched_at 제외). date 는 datetime.date
DAILY_COLUMNS: tuple[str, ...] = ("symbol", "date", "open", "high", "low", "close", "volume", "value")


class DailyBarRepository(Repository):
    """일봉 CRUD + DataFrame 저장·조회."""

    table = "daily_bars"
    key_columns = ("symbol", "date")
    columns = (*DAILY_COLUMNS, "adjusted", "fetched_at")
    # 합칠 때: 나중에 받은 쪽을 쓴다 (수정주가는 받은 시점 기준으로 바뀔 수 있다)
    merge_update_when = "excluded.fetched_at > daily_bars.fetched_at"

    def upsert_frame(self, frame: pd.DataFrame, adjusted: bool) -> int:
        """일봉 DataFrame 을 upsert 한다.

        입력: frame (DAILY_COLUMNS, date 는 datetime.date), adjusted (수정주가 여부)
        출력: 저장한 행 수
        """
        fetched_at = now_db()
        records = [{
            "symbol": str(row.symbol), "date": date_to_db(row.date),
            "open": int(row.open), "high": int(row.high), "low": int(row.low), "close": int(row.close),
            "volume": int(row.volume), "value": int(row.value),
            "adjusted": int(adjusted), "fetched_at": fetched_at,
        } for row in frame.itertuples(index=False)]
        return self.upsert_many(records)

    def read_frame(self, symbols: Sequence[str] | None = None, start: dt.date | None = None,
                   end: dt.date | None = None) -> pd.DataFrame:
        """일봉 조회.

        입력: symbols (None 이면 전부), start·end (양 끝 포함, None 이면 제한 없음)
        출력: DAILY_COLUMNS DataFrame (symbol, date 순 정렬). date 는 datetime.date
        """
        conditions: list[str] = []
        values: list[Any] = []
        if symbols is not None:
            symbols = list(symbols)
            if not symbols:
                return pd.DataFrame(columns=list(DAILY_COLUMNS))
            conditions.append(f"symbol IN ({', '.join('?' for _ in symbols)})")
            values.extend(symbols)
        if start is not None:
            conditions.append("date >= ?")
            values.append(date_to_db(start))
        if end is not None:
            conditions.append("date <= ?")
            values.append(date_to_db(end))
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = self.db.query(f"SELECT {', '.join(DAILY_COLUMNS)} FROM daily_bars {where} ORDER BY symbol, date",
                             values)
        frame = pd.DataFrame([dict(row) for row in rows], columns=list(DAILY_COLUMNS))
        frame["date"] = frame["date"].map(date_from_db)
        return frame

    def first_dates(self, symbols: Sequence[str]) -> dict[str, dt.date]:
        """종목별 저장된 가장 이른 일봉 날짜. 일봉이 없는 종목은 결과에 없다."""
        symbols = list(symbols)
        if not symbols:
            return {}
        rows = self.db.query(f"SELECT symbol, MIN(date) AS first FROM daily_bars "
                             f"WHERE symbol IN ({', '.join('?' for _ in symbols)}) GROUP BY symbol", symbols)
        return {row["symbol"]: date_from_db(row["first"]) for row in rows}

    def trading_days(self, symbol: str, start: dt.date | None = None, end: dt.date | None = None) -> list[dt.date]:
        """그 종목 일봉이 있는 날 (오름차순). 기준 종목(005930)으로 거래일을 정할 때 쓴다."""
        return list(self.read_frame([symbol], start, end)["date"])
