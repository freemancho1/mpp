"""수집 대상 저장소 (테이블 collect_targets).

출처(source)
- universe: 월별 학습 종목군에 한 번이라도 든 종목 (collect/universe.py 가 채운다)
- context : 시장 맥락용 종목 (universe.yaml context_symbols, 예: 069500 KODEX 200)
- manual  : 사람이 catalog 로 살펴본 뒤 직접 넣은 종목 (targets add 명령)

분봉 백필(collect/minute.py)은 출처와 관계없이 enabled = 1 인 종목의 합집합을 받는다.
대상을 빼고 싶으면 지우지 않고 disable 한다. 이미 받은 분봉은 그대로 남고 새로 받지만 않는다.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from mps.store.base import Repository, now_db

SOURCES: tuple[str, ...] = ("context", "manual", "universe")


class TargetRepository(Repository):
    """수집 대상 CRUD + 출처 단위 동기화."""

    table = "collect_targets"
    key_columns = ("symbol", "source")
    columns = ("symbol", "source", "enabled", "note", "created_at", "updated_at")

    def add(self, symbol: str, source: str, note: str = "") -> None:
        """대상을 넣는다. 이미 있으면 다시 켜고(enabled = 1) note 를 바꾼다 (created_at 은 그대로).

        입력: symbol (종목코드), source (SOURCES 중 하나), note (메모)
        """
        _check_source(source)
        now = now_db()
        with self.db.transaction():
            if self.get(symbol=symbol, source=source) is None:
                self.create({"symbol": symbol, "source": source, "enabled": 1, "note": note,
                             "created_at": now, "updated_at": now})
            else:
                self.update({"enabled": 1, "note": note, "updated_at": now}, symbol=symbol, source=source)

    def set_enabled(self, symbol: str, source: str, enabled: bool) -> bool:
        """대상을 켜거나 끈다. 출력: 그런 행이 있었는지."""
        _check_source(source)
        return self.update({"enabled": int(enabled), "updated_at": now_db()}, symbol=symbol, source=source)

    def sync_source(self, source: str, symbols: Iterable[str], note: str = "") -> dict[str, int]:
        """한 출처의 대상을 symbols 와 같게 맞춘다 (한 트랜잭션).

        - symbols 에 있으면 add (없으면 추가, 꺼져 있으면 다시 켬)
        - 그 출처에 있지만 symbols 에 없으면 끈다 (지우지 않는다)
        출력: {"enabled": 켜진 수, "disabled": 이번에 끈 수}
        """
        _check_source(source)
        wanted = list(dict.fromkeys(symbols))   # 순서를 지키며 중복 제거
        wanted_set = set(wanted)
        disabled = 0
        with self.db.transaction():
            for symbol in wanted:
                self.add(symbol, source, note)
            for row in self.list({"source": source, "enabled": 1}):
                if row["symbol"] not in wanted_set:
                    self.set_enabled(row["symbol"], source, False)
                    disabled += 1
        return {"enabled": len(wanted), "disabled": disabled}

    def active_symbols(self) -> list[str]:
        """켜진 대상 종목의 합집합.

        순서: context → manual → universe, 같은 출처 안에서는 종목코드 순.
        맥락 종목을 앞에 두는 이유: 날짜마다 맥락 종목이 먼저 저장돼야 그날 데이터를 학습에 쓸 수 있다.
        """
        rows = self.list({"enabled": 1})
        order = {source: index for index, source in enumerate(SOURCES)}
        rows.sort(key=lambda row: (order[row["source"]], row["symbol"]))
        return list(dict.fromkeys(row["symbol"] for row in rows))

    def summary(self) -> list[dict[str, Any]]:
        """출처별 켜짐·꺼짐 개수 (status 명령)."""
        rows = self.db.query(
            "SELECT source, SUM(enabled) AS enabled, COUNT(*) - SUM(enabled) AS disabled "
            "FROM collect_targets GROUP BY source ORDER BY source")
        return [dict(row) for row in rows]


def _check_source(source: str) -> None:
    if source not in SOURCES:
        raise ValueError(f"source 는 {SOURCES} 중 하나여야 합니다: {source!r}")
