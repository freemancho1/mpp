"""수집 1단계: KIS 종목 마스터 → instruments 테이블.

- kis.yaml masters 의 시장마다 마스터를 받아 upsert 한다 (하루 여러 번 돌려도 같은 결과)
- 마스터에서 사라진 종목은 지우지 않는다 (상장폐지 종목도 학습 기록으로 남긴다)
- 자주 쓰는 필드는 컬럼으로, 나머지 마스터 필드는 extra_json 에 모두 넣는다
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Sequence
from typing import Any

import httpx
import pandas as pd

from mps.kis.master import MasterSource, fetch_master
from mps.store import Store
from mps.store.base import date_to_db, now_db

log = logging.getLogger(__name__)

# 컬럼으로 따로 두는 마스터 필드 (extra_json 에 다시 넣지 않는다)
_COLUMN_FIELDS: frozenset[str] = frozenset({
    "symbol", "name", "market", "group", "is_preferred", "kospi200_sector", "spac", "managed", "halted",
    "listed_date", "base_price", "market_cap",
})


def _listed_date(value: str) -> str | None:
    """마스터 상장일 'YYYYMMDD' → 'YYYY-MM-DD'. 비었거나 형식이 틀리면 None."""
    try:
        return dt.datetime.strptime(value, "%Y%m%d").date().isoformat()
    except ValueError:
        return None


def master_to_records(master: pd.DataFrame, master_date: dt.date) -> list[dict[str, Any]]:
    """kis.master.fetch_master 결과 → instruments 레코드 목록.

    플래그 해석 (2026-10-21 받은 실제 파일 기준)
    - kospi200_sector: KOSPI200 섹터 코드. "0"·빈칸이 아니면 KOSPI200 구성 종목
    - spac·managed·halted: "Y" 이면 해당
    """
    updated_at = now_db()
    day = date_to_db(master_date)
    records: list[dict[str, Any]] = []
    for row in master.to_dict("records"):
        # numpy 정수 등은 .item() 으로 파이썬 값으로 바꿔야 JSON 으로 쓸 수 있다
        extra = {key: (value.item() if hasattr(value, "item") else value)
                 for key, value in row.items() if key not in _COLUMN_FIELDS}
        records.append({
            "symbol": row["symbol"], "name": row["name"], "market": row["market"], "group_code": row["group"],
            "is_preferred": int(bool(row["is_preferred"])),
            "is_kospi200": int(row.get("kospi200_sector", "") not in ("", "0")),
            "is_spac": int(row.get("spac") == "Y"),
            "is_managed": int(row.get("managed") == "Y"),
            "is_halted": int(row.get("halted") == "Y"),
            "listed_date": _listed_date(str(row.get("listed_date", ""))),
            "base_price": int(row["base_price"]) if "base_price" in row else None,
            "market_cap": int(row["market_cap"]) if "market_cap" in row else None,
            "extra_json": json.dumps(extra, ensure_ascii=False),
            "master_date": day, "updated_at": updated_at,
        })
    return records


def collect_master(store: Store, sources: Sequence[MasterSource], today: dt.date,
                   http: httpx.Client | None = None) -> dict[str, int]:
    """시장별 마스터를 받아 instruments 에 upsert 한다.

    입력: store, sources (load_master_sources 결과), today (마스터 받은 날 KST), http (테스트용 주입)
    출력: {시장: 저장한 종목 수}
    """
    counts: dict[str, int] = {}
    for source in sources:
        master = fetch_master(source, http)
        counts[source.market] = store.instruments.upsert_many(master_to_records(master, today))
        log.info("종목 마스터 %s: %d종목 저장", source.market, counts[source.market])
    return counts
