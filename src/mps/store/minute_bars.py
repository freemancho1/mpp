"""1분봉 저장소 (테이블 minute_bars).

- 쓰는 곳: collect/minute.py. 종목·날짜 하루치를 다 받은 뒤에만 한 번에 저장한다 (반쪽짜리 하루가 남지 않게)
- 읽는 곳: 학습 모듈 (피처·라벨), 통계 모듈 (거래 시점 가격 확인)
- ts 는 봉 시작 시각. DataFrame 에서는 KST 시간대가 있는 pandas 시각으로 주고받는다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db, ts_series_from_db, ts_series_to_db

# DataFrame 으로 주고받을 때의 컬럼 (date 는 저장할 때 ts 에서 만든다)
MINUTE_COLUMNS: tuple[str, ...] = ("symbol", "ts", "open", "high", "low", "close", "volume", "acml_value")


class MinuteBarRepository(Repository):
    """분봉 CRUD + DataFrame 저장·조회."""

    table = "minute_bars"
    key_columns = ("symbol", "ts")
    columns = ("symbol", "ts", "date", "open", "high", "low", "close", "volume", "acml_value")
    # 합칠 때: 이미 있는 봉은 그대로 둔다 (하루치를 다 받은 뒤에만 저장하고 지난 분봉은 바뀌지 않는다)
    merge_update_when = None

    def upsert_frame(self, frame: pd.DataFrame) -> int:
        """분봉 DataFrame 을 upsert 한다.

        입력: frame (MINUTE_COLUMNS, ts 는 시간대 있는 pandas 시각. 없으면 NaiveDatetimeError)
        출력: 저장한 행 수
        """
        if frame.empty:
            return 0
        ts_ns = ts_series_to_db(frame["ts"])
        # 날짜 컬럼은 KST 기준 날짜 (UTC 날짜로 하면 09:00 이전 봉이 전날로 들어간다)
        days = ts_series_from_db(ts_ns).dt.strftime("%Y-%m-%d")
        records = [{
            "symbol": str(symbol), "ts": int(ts), "date": day,
            "open": int(o), "high": int(h), "low": int(low), "close": int(c),
            "volume": int(v), "acml_value": int(a),
        } for symbol, ts, day, o, h, low, c, v, a in zip(
            frame["symbol"], ts_ns, days, frame["open"], frame["high"], frame["low"], frame["close"],
            frame["volume"], frame["acml_value"])]
        return self.upsert_many(records)

    def read_frame(self, symbols: Sequence[str] | None = None, start: dt.date | None = None,
                   end: dt.date | None = None) -> pd.DataFrame:
        """분봉 조회.

        입력: symbols (None 이면 전부), start·end (KST 날짜, 양 끝 포함)
        출력: MINUTE_COLUMNS DataFrame (symbol, ts 순). ts 는 KST 시간대 pandas 시각
        """
        conditions: list[str] = []
        values: list[Any] = []
        if symbols is not None:
            symbols = list(symbols)
            if not symbols:
                return _empty_frame()
            conditions.append(f"symbol IN ({', '.join('?' for _ in symbols)})")
            values.extend(symbols)
        if start is not None:
            conditions.append("date >= ?")
            values.append(date_to_db(start))
        if end is not None:
            conditions.append("date <= ?")
            values.append(date_to_db(end))
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        rows = self.db.query(f"SELECT {', '.join(MINUTE_COLUMNS)} FROM minute_bars {where} ORDER BY symbol, ts",
                             values)
        if not rows:
            return _empty_frame()
        frame = pd.DataFrame([dict(row) for row in rows], columns=list(MINUTE_COLUMNS))
        frame["ts"] = ts_series_from_db(frame["ts"])
        return frame

    def saved_symbols(self, day: dt.date) -> set[str]:
        """그 날짜에 분봉이 저장된 종목 집합."""
        rows = self.db.query("SELECT DISTINCT symbol FROM minute_bars WHERE date = ?", [date_to_db(day)])
        return {row["symbol"] for row in rows}

    def day_counts(self) -> list[tuple[dt.date, int]]:
        """날짜별 저장 종목 수 (status 명령). 출력: [(날짜, 종목 수), ...] 날짜 순."""
        rows = self.db.query("SELECT date, COUNT(DISTINCT symbol) AS symbols FROM minute_bars "
                             "GROUP BY date ORDER BY date")
        return [(date_from_db(row["date"]), int(row["symbols"])) for row in rows]

    def delete_day(self, symbol: str, day: dt.date) -> int:
        """종목·날짜 하루치를 지운다 (사람이 다시 받고 싶을 때). 출력: 지운 행 수."""
        cursor = self.db.execute("DELETE FROM minute_bars WHERE symbol = ? AND date = ?", [symbol, date_to_db(day)])
        return cursor.rowcount


def _empty_frame() -> pd.DataFrame:
    """빈 결과도 ts 열이 KST 시각 형식이게 만든다 (받는 쪽이 dtype 을 따로 확인하지 않아도 되게)."""
    frame = pd.DataFrame(columns=list(MINUTE_COLUMNS))
    frame["ts"] = pd.Series([], dtype="datetime64[ns, Asia/Seoul]")
    return frame
