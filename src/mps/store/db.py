"""SQLite 연결, 트랜잭션, 스키마 버전(마이그레이션) 관리.

- 4개 모듈이 모두 DB 파일 하나(paths.yaml db_file)를 함께 쓴다
- 스키마 버전은 SQLite 파일 머리의 PRAGMA user_version 에 둔다. migrations.py 의 단계를
  버전 순서대로 한 번씩만 적용한다. 지난 단계는 고치지 않고 새 단계를 덧붙인다 (CLAUDE.md 5절)
- 연결은 autocommit 모드(isolation_level=None)로 열고, 여러 문장을 묶을 때만 transaction() 으로 감싼다
  파이썬 sqlite3 의 암묵적 BEGIN 을 쓰지 않아 언제 커밋되는지가 코드에 드러나게 하려는 것이다
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mps.store.migrations import MIGRATIONS, Migration

log = logging.getLogger(__name__)

# 메모리 DB 경로 (테스트용). 파일을 만들지 않는다
MEMORY: str = ":memory:"

# 다른 프로세스가 쓰는 중이면 이 시간(밀리초)까지 기다렸다가 실패한다
# (예: 분봉 백필이 쓰는 동안 status 명령이 읽을 때)
_BUSY_TIMEOUT_MS: int = 10_000


class StoreError(RuntimeError):
    """저장소 계층 오류 (제약 조건 위반, 스키마 버전 불일치 등)."""


class Database:
    """SQLite 연결 하나를 감싼 객체.

    입력: path (DB 파일 경로 또는 ":memory:"), migrations (None 이면 migrations.MIGRATIONS. 테스트에서 바꿔 끼운다)
    - 열 때 마이그레이션을 적용한다 (auto_migrate=False 면 적용하지 않는다)
    - 같은 스레드에서만 쓴다 (sqlite3 기본 규칙). 거래 모듈의 비동기 엔진은 to_thread 로 부른다
    """

    def __init__(self, path: Path | str, migrations: Sequence[Migration] | None = None,
                 auto_migrate: bool = True) -> None:
        self.path = str(path)
        self._migrations = tuple(MIGRATIONS if migrations is None else migrations)
        _check_migration_order(self._migrations)
        if self.path != MEMORY:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        # 조회 결과를 컬럼 이름으로 꺼낼 수 있게 한다 (row["symbol"])
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != MEMORY:
            # WAL: 쓰는 동안에도 다른 프로세스가 읽을 수 있다 (백필 중 status 확인)
            self._conn.execute("PRAGMA journal_mode = WAL")
            # WAL 에서는 NORMAL 로도 정전 때 DB 가 깨지지 않는다 (마지막 커밋 몇 개만 잃을 수 있다)
            self._conn.execute("PRAGMA synchronous = NORMAL")
        if auto_migrate:
            self.migrate()

    # ----- 연결 -----

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """with 블록 안의 문장을 하나의 트랜잭션으로 묶는다. 예외가 나면 모두 되돌린다.

        이미 트랜잭션 안이면 바깥 트랜잭션에 합친다 (저장소 메서드끼리 서로 불러도 되게).
        """
        if self._conn.in_transaction:
            yield
            return
        self._conn.execute("BEGIN")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    # ----- 다른 DB 파일 -----

    @contextmanager
    def attached(self, path: Path | str, schema: str) -> Iterator[None]:
        """다른 DB 파일을 schema 이름으로 붙였다가 with 블록이 끝나면 뗀다 (DB 합치기용).

        예외: 파일이 없거나, 이 DB 와 같은 파일이거나, 스키마 버전이 0(빈 파일)이거나 코드보다 높으면 StoreError
        """
        if not schema.isidentifier():
            raise ValueError(f"schema 이름이 잘못되었습니다: {schema!r}")
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise StoreError(f"DB 파일이 없습니다: {source}")
        if self.path != MEMORY and source == Path(self.path).expanduser().resolve():
            raise StoreError("자기 자신과는 합칠 수 없습니다")
        self._conn.execute(f"ATTACH DATABASE ? AS {schema}", (str(source),))
        try:
            version = int(self.query_value(f"PRAGMA {schema}.user_version"))
            # 버전 0 = 마이그레이션 전 빈 파일 또는 SQLite 가 아닌 파일. 높으면 이 코드가 모르는 테이블 모양이다
            if version < 1 or version > self.latest_version:
                raise StoreError(f"붙인 DB 의 스키마 버전({version})을 이 코드(1~{self.latest_version})가 다룰 수 없습니다")
            yield
        finally:
            self._conn.execute(f"DETACH DATABASE {schema}")

    def backup_to(self, path: Path | str) -> Path:
        """이 DB 를 새 파일 하나로 복사한다 (SQLite backup API, 다른 프로세스가 쓰는 중이어도 한 시점의 사본).

        WAL 모드에서 DB 파일만 복사하면 -wal 에 남은 최근 커밋을 빠뜨릴 수 있어 파일 복사 대신 이것을 쓴다.
        예외: 대상 파일이 이미 있으면 StoreError (덮어쓰지 않는다)
        """
        target = Path(path).expanduser()
        if target.exists():
            raise StoreError(f"이미 있는 파일에는 쓰지 않습니다: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        destination = sqlite3.connect(str(target))
        try:
            self._conn.backup(destination)
            # 사본은 파일 하나로 옮기므로 -wal 없이 완결되게 롤백 저널 모드로 둔다 (열 때 Database 가 다시 WAL 로 바꾼다)
            destination.execute("PRAGMA journal_mode = DELETE")
        finally:
            destination.close()
        return target

    # ----- 실행 -----

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        """SQL 한 문장 실행. 제약 조건 위반은 StoreError 로 바꿔 올린다."""
        try:
            return self._conn.execute(sql, tuple(params))
        except sqlite3.IntegrityError as e:
            raise StoreError(f"제약 조건 위반: {e}") from e

    def executemany(self, sql: str, rows: Iterable[Sequence[Any]]) -> int:
        """같은 SQL 을 여러 행에 실행한다 (한 트랜잭션). 출력: 처리한 행 수."""
        with self.transaction():
            try:
                cursor = self._conn.executemany(sql, rows)
            except sqlite3.IntegrityError as e:
                raise StoreError(f"제약 조건 위반: {e}") from e
        return cursor.rowcount

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        """조회 SQL 실행. 출력: 행 목록 (row["컬럼"] 으로 꺼낸다)."""
        return self._conn.execute(sql, tuple(params)).fetchall()

    def query_value(self, sql: str, params: Sequence[Any] = ()) -> Any:
        """값 하나를 돌려주는 조회 (예: COUNT). 행이 없으면 None."""
        row = self._conn.execute(sql, tuple(params)).fetchone()
        return None if row is None else row[0]

    # ----- 스키마 버전 -----

    @property
    def schema_version(self) -> int:
        """지금 DB 파일의 스키마 버전 (PRAGMA user_version)."""
        return int(self.query_value("PRAGMA user_version"))

    @property
    def latest_version(self) -> int:
        """코드가 아는 마지막 스키마 버전."""
        return self._migrations[-1].version if self._migrations else 0

    def migrate(self) -> list[Migration]:
        """아직 적용하지 않은 마이그레이션을 버전 순서대로 적용한다.

        출력: 이번에 적용한 단계 목록
        예외: DB 버전이 코드보다 높으면 StoreError (새 코드로 만든 DB 를 옛 코드로 열지 않게)
        """
        current = self.schema_version
        if current > self.latest_version:
            raise StoreError(f"DB 스키마 버전({current})이 코드({self.latest_version})보다 높습니다. 코드를 갱신하세요")
        applied: list[Migration] = []
        for migration in self._migrations:
            if migration.version <= current:
                continue
            # 한 단계 = 한 트랜잭션. 중간에 실패하면 그 단계 전체를 되돌리고 버전도 그대로 둔다
            with self.transaction():
                for statement in _split_statements(migration.sql):
                    self._conn.execute(statement)
                # PRAGMA 는 ? 바인딩을 받지 않는다. version 은 코드의 정수라 문자열로 넣어도 안전하다
                self._conn.execute(f"PRAGMA user_version = {int(migration.version)}")
            log.info("DB 마이그레이션 %d 적용 (%s: %s)", migration.version, migration.module, migration.description)
            applied.append(migration)
        return applied


def _check_migration_order(migrations: Sequence[Migration]) -> None:
    """버전이 1부터 빠짐없이 1씩 늘어나는지 확인한다 (덧붙이기 실수를 열 때 바로 잡는다)."""
    for expected, migration in enumerate(migrations, start=1):
        if migration.version != expected:
            raise StoreError(f"마이그레이션 버전은 1부터 연속이어야 합니다: {expected} 자리에 {migration.version}")


def _split_statements(sql: str) -> list[str]:
    """마이그레이션 SQL 을 문장 단위로 나눈다.

    sqlite3.executescript 는 트랜잭션을 강제로 커밋해 버려서 쓰지 않는다.
    sqlite3.complete_statement 로 세미콜론이 문장 끝인지 확인해 문자열 안의 ; 에 속지 않는다.
    """
    statements: list[str] = []
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    # 마지막에 주석만 남은 것은 문장이 아니므로 버린다
    leftover = [line for line in buffer.splitlines() if line.strip() and not line.strip().startswith("--")]
    if leftover:
        raise StoreError(f"끝나지 않은 SQL 문장이 있습니다: {buffer.strip()[:80]}")
    return statements
