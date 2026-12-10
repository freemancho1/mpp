"""종목 마스터 저장소 (테이블 instruments).

- 쓰는 곳: collect/master.py (KIS 마스터 파일 → upsert)
- 읽는 곳: collect/daily.py (일봉 받을 종목), collect/universe.py (우선주 구분), collect/catalog.py (탐색)
- 마스터에서 사라진 종목도 지우지 않는다. 상장폐지 종목도 학습에 넣어 생존 편향을 줄이기 위해서다
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mps.store.base import Repository


class InstrumentRepository(Repository):
    """종목 마스터 CRUD + 탐색용 조회."""

    table = "instruments"
    key_columns = ("symbol",)
    columns = ("symbol", "name", "market", "group_code", "is_preferred", "is_kospi200", "is_spac", "is_managed",
               "is_halted", "listed_date", "base_price", "market_cap", "extra_json", "master_date", "updated_at")
    # 합칠 때: 나중에 받은 마스터를 쓴다
    merge_update_when = "excluded.updated_at > instruments.updated_at"

    def symbols(self, groups: Sequence[str] | None = None, market: str | None = None) -> list[str]:
        """종목코드 목록 (오름차순). groups: 증권 그룹코드 목록 (None 이면 전부), market: 시장 (None 이면 전부)."""
        where: dict[str, Any] = {}
        if groups is not None:
            where["group_code"] = list(groups)
        if market is not None:
            where["market"] = market
        return [row["symbol"] for row in self.list(where, order_by=["symbol"])]

    def preferred_symbols(self) -> set[str]:
        """우선주 종목코드 집합 (학습 종목군에서 우선주를 뺄 때 쓴다)."""
        return {row["symbol"] for row in self.list({"is_preferred": 1})}

    def group_summary(self) -> list[dict[str, Any]]:
        """증권 그룹별 종목 수와 플래그별 개수 (catalog groups 명령).

        출력: [{market, group_code, total, preferred, kospi200, spac, managed, halted}, ...] 종목 수 내림차순
        """
        rows = self.db.query(
            "SELECT market, group_code, COUNT(*) AS total, SUM(is_preferred) AS preferred, "
            "SUM(is_kospi200) AS kospi200, SUM(is_spac) AS spac, SUM(is_managed) AS managed, "
            "SUM(is_halted) AS halted "
            "FROM instruments GROUP BY market, group_code ORDER BY total DESC")
        return [dict(row) for row in rows]

    def search(self, text: str, limit: int = 30) -> list[dict[str, Any]]:
        """종목명 또는 코드에 text 가 들어 있는 종목 (catalog search 명령)."""
        # LIKE 의 특수문자(%, _)를 그대로 찾도록 이스케이프한다
        escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        rows = self.db.query(
            "SELECT * FROM instruments WHERE name LIKE ? ESCAPE '\\' OR symbol LIKE ? ESCAPE '\\' "
            "ORDER BY symbol LIMIT ?", [pattern, pattern, int(limit)])
        return [dict(row) for row in rows]
