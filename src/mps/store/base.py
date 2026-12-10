"""저장소 클래스 공통 틀 (CRUD)과 저장값 변환.

모든 저장소 클래스는 Repository 를 물려받아 같은 모양의 메서드를 가진다
- create(record)            : 새 행 추가. 같은 키가 있으면 StoreError
- get(**key)                : 키로 한 행 조회. 없으면 None
- list(where, order_by, limit) : 조건(같음, 목록이면 IN)으로 여러 행 조회
- count(where)              : 조건에 맞는 행 수
- update(changes, **key)    : 키로 찾은 행의 일부 컬럼 수정. 출력: 수정했는지
- delete(**key)             : 키로 찾은 행 삭제. 출력: 삭제했는지
- upsert_many(records)      : 여러 행을 "있으면 교체, 없으면 추가" (수집기가 쓰는 기본 저장 방식)
레코드는 저장값 그대로의 dict 다 (날짜는 'YYYY-MM-DD', 시각은 epoch ns).
각 저장소는 이 위에 DataFrame·datetime 을 주고받는 편의 메서드를 더한다.

시각·날짜 변환은 이 파일의 함수만 쓴다 (CLAUDE.md 5절). 시간대 없는 시각은 거부한다.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import pandas as pd

from mps.common.timeutil import KST, NaiveDatetimeError, from_epoch_ns, now_kst, to_epoch_ns
from mps.store.db import Database, StoreError

# ----- 저장값 변환 -----


def ts_to_db(value: dt.datetime) -> int:
    """aware datetime → 저장값 (epoch ns). naive 면 NaiveDatetimeError."""
    return to_epoch_ns(value)


def ts_from_db(value: int) -> dt.datetime:
    """저장값 (epoch ns) → KST aware datetime."""
    return from_epoch_ns(value)


def now_db() -> int:
    """지금 시각의 저장값. created_at·updated_at·fetched_at 에 쓴다."""
    return to_epoch_ns(now_kst())


def date_to_db(value: dt.date) -> str:
    """date → 'YYYY-MM-DD'. datetime 을 넣으면 시간대 해석이 모호해서 거부한다."""
    if isinstance(value, dt.datetime):
        raise TypeError("날짜 컬럼에는 datetime 이 아니라 date 를 넣는다 (KST 날짜는 kst_date 로 구한다)")
    return value.isoformat()


def date_from_db(value: str) -> dt.date:
    """'YYYY-MM-DD' → date."""
    return dt.date.fromisoformat(value)


def ts_series_to_db(series: pd.Series) -> pd.Series:
    """시간대 있는 pandas 시각 열 → epoch ns 정수 열. 시간대 없는 열이면 NaiveDatetimeError."""
    if not isinstance(series.dtype, pd.DatetimeTZDtype):
        raise NaiveDatetimeError(f"시각 열에 시간대 정보가 없습니다 (dtype={series.dtype})")
    # 시간대 있는 열을 UTC 로 바꾼 뒤 정수로 보면 epoch ns 다 (단위를 ns 로 맞춘다)
    return series.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64")


def ts_series_from_db(series: pd.Series) -> pd.Series:
    """epoch ns 정수 열 → KST 시간대 pandas 시각 열."""
    return pd.to_datetime(series.astype("int64"), unit="ns", utc=True).dt.tz_convert(KST)


# ----- 저장소 공통 틀 -----


class Repository:
    """테이블 하나에 대한 CRUD. 물려받는 클래스는 table·key_columns·columns 를 정한다.

    컬럼 이름은 SQL 에 ? 로 넣을 수 없어 문자열로 끼워 넣는다. 그래서 들어온 이름을 columns 와
    대조해 모르는 이름은 모두 거부한다 (SQL 주입 방지).
    """

    table: ClassVar[str]
    key_columns: ClassVar[tuple[str, ...]]
    columns: ClassVar[tuple[str, ...]]   # 키를 포함한 전체 컬럼
    # merge_from 에서 키가 겹칠 때 들어온 행(excluded)으로 바꿀 조건 (SQL). None 이면 이 DB 의 행을 그대로 둔다
    merge_update_when: ClassVar[str | None] = None

    def __init__(self, db: Database) -> None:
        self.db = db

    # ----- 이름 검사 -----

    def _check_columns(self, names: Iterable[str]) -> list[str]:
        names = list(names)
        unknown = [name for name in names if name not in self.columns]
        if unknown:
            raise ValueError(f"{self.table} 에 없는 컬럼입니다: {unknown}")
        return names

    def _key_clause(self, key: Mapping[str, Any]) -> tuple[str, list[Any]]:
        """키 전체가 주어졌는지 확인하고 'a = ? AND b = ?' 와 값 목록을 만든다."""
        if set(key) != set(self.key_columns):
            raise ValueError(f"{self.table} 키는 {self.key_columns} 전부여야 합니다: {sorted(key)}")
        return " AND ".join(f"{name} = ?" for name in self.key_columns), [key[name] for name in self.key_columns]

    def _where_clause(self, where: Mapping[str, Any] | None) -> tuple[str, list[Any]]:
        """조건 dict → 'WHERE ...' 와 값 목록. 값이 list/tuple/set 이면 IN, 아니면 같음."""
        if not where:
            return "", []
        parts: list[str] = []
        values: list[Any] = []
        for name in self._check_columns(where):
            value = where[name]
            if isinstance(value, (list, tuple, set, frozenset)):
                items = list(value)
                if not items:
                    # 빈 목록 IN 은 아무 행도 맞지 않는다 (SQL 의 IN () 은 문법 오류라 직접 처리)
                    parts.append("0")
                    continue
                parts.append(f"{name} IN ({', '.join('?' for _ in items)})")
                values.extend(items)
            else:
                parts.append(f"{name} = ?")
                values.append(value)
        return "WHERE " + " AND ".join(parts), values

    # ----- CRUD -----

    def create(self, record: Mapping[str, Any]) -> None:
        """새 행을 추가한다. 키가 이미 있거나 필수 컬럼이 비면 StoreError."""
        names = self._check_columns(record)
        placeholders = ", ".join("?" for _ in names)
        self.db.execute(f"INSERT INTO {self.table} ({', '.join(names)}) VALUES ({placeholders})",
                        [record[name] for name in names])

    def get(self, **key: Any) -> dict[str, Any] | None:
        """키로 한 행을 찾는다. 출력: dict 또는 None."""
        clause, values = self._key_clause(key)
        rows = self.db.query(f"SELECT * FROM {self.table} WHERE {clause}", values)
        return dict(rows[0]) if rows else None

    def list(self, where: Mapping[str, Any] | None = None, order_by: Sequence[str] | None = None,
             limit: int | None = None) -> list[dict[str, Any]]:
        """조건에 맞는 행 목록. order_by 는 컬럼 이름 (앞에 '-' 를 붙이면 내림차순)."""
        clause, values = self._where_clause(where)
        sql = f"SELECT * FROM {self.table} {clause}"
        if order_by:
            terms = []
            for term in order_by:
                descending = term.startswith("-")
                name = self._check_columns([term.lstrip("-")])[0]
                terms.append(f"{name} DESC" if descending else name)
            sql += " ORDER BY " + ", ".join(terms)
        if limit is not None:
            sql += " LIMIT ?"
            values.append(int(limit))
        return [dict(row) for row in self.db.query(sql, values)]

    def count(self, where: Mapping[str, Any] | None = None) -> int:
        """조건에 맞는 행 수."""
        clause, values = self._where_clause(where)
        return int(self.db.query_value(f"SELECT COUNT(*) FROM {self.table} {clause}", values))

    def update(self, changes: Mapping[str, Any], **key: Any) -> bool:
        """키로 찾은 행의 컬럼을 고친다. 키 컬럼은 고칠 수 없다. 출력: 고친 행이 있었는지."""
        names = self._check_columns(changes)
        if not names:
            raise ValueError("고칠 컬럼이 없습니다")
        if set(names) & set(self.key_columns):
            raise ValueError(f"키 컬럼은 고칠 수 없습니다 (delete 후 create): {self.key_columns}")
        clause, key_values = self._key_clause(key)
        cursor = self.db.execute(
            f"UPDATE {self.table} SET {', '.join(f'{name} = ?' for name in names)} WHERE {clause}",
            [changes[name] for name in names] + key_values)
        return cursor.rowcount > 0

    def delete(self, **key: Any) -> bool:
        """키로 찾은 행을 지운다. 출력: 지운 행이 있었는지. 수집기는 부르지 않는다 (사람이 명시적으로 쓴다)."""
        clause, values = self._key_clause(key)
        return self.db.execute(f"DELETE FROM {self.table} WHERE {clause}", values).rowcount > 0

    def upsert_many(self, records: Iterable[Mapping[str, Any]]) -> int:
        """여러 행을 한 트랜잭션으로 "있으면 교체, 없으면 추가" 한다.

        입력: 같은 컬럼 구성의 dict 들 (키 컬럼 포함 필수)
        출력: 처리한 행 수
        """
        records = list(records)
        if not records:
            return 0
        names = self._check_columns(records[0])
        missing_keys = [name for name in self.key_columns if name not in names]
        if missing_keys:
            raise ValueError(f"upsert 에는 키 컬럼이 모두 있어야 합니다: {missing_keys}")
        if any(set(record) != set(names) for record in records):
            raise ValueError("upsert 레코드들의 컬럼 구성이 서로 다릅니다")
        non_keys = [name for name in names if name not in self.key_columns]
        # ON CONFLICT ... DO UPDATE: 키가 같으면 키 아닌 컬럼을 새 값(excluded)으로 바꾼다
        # 키만 있는 레코드면 바꿀 것이 없으므로 DO NOTHING
        update_sql = (f"DO UPDATE SET {', '.join(f'{name} = excluded.{name}' for name in non_keys)}"
                      if non_keys else "DO NOTHING")
        sql = (f"INSERT INTO {self.table} ({', '.join(names)}) VALUES ({', '.join('?' for _ in names)}) "
               f"ON CONFLICT ({', '.join(self.key_columns)}) {update_sql}")
        self.db.executemany(sql, ([record[name] for name in names] for record in records))
        return len(records)

    def merge_from(self, schema: str, where: Mapping[str, Any] | None = None) -> int:
        """ATTACH 한 다른 DB(schema)의 같은 테이블 행을 키 기준으로 이 DB 에 합친다 (한 트랜잭션).

        입력: schema (Database.attached 로 붙인 이름), where (원본에서 고를 행 조건, 큰 테이블을 나눠 합칠 때)
        출력: 추가하거나 바꾼 행 수
        - 키가 없으면 추가, 있으면 merge_update_when 이 참일 때만 들어온 행으로 바꾼다. 행을 지우지 않는다
        """
        if not schema.isidentifier():
            raise ValueError(f"schema 이름이 잘못되었습니다: {schema!r}")
        names = ", ".join(self.columns)
        clause, values = self._where_clause(where)
        non_keys = [name for name in self.columns if name not in self.key_columns]
        conflict = "DO NOTHING"
        if self.merge_update_when is not None and non_keys:
            conflict = (f"DO UPDATE SET {', '.join(f'{name} = excluded.{name}' for name in non_keys)} "
                        f"WHERE {self.merge_update_when}")
        # SELECT 뒤에 바로 ON CONFLICT 가 오면 SQLite 가 JOIN 의 ON 으로 읽으므로 WHERE 를 반드시 둔다
        sql = (f"INSERT INTO main.{self.table} ({names}) SELECT {names} FROM {schema}.{self.table} "
               f"{clause or 'WHERE 1'} ON CONFLICT ({', '.join(self.key_columns)}) {conflict}")
        with self.db.transaction():
            return self.db.execute(sql, values).rowcount


__all__ = [
    "Repository", "StoreError", "date_from_db", "date_to_db", "now_db", "ts_from_db", "ts_series_from_db",
    "ts_series_to_db", "ts_to_db",
]
