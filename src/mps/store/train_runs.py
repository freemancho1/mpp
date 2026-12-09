"""학습 실행 기록 저장소 (테이블 train_runs).

- 쓰는 곳: scripts/train.py (run, holdout). 읽는 곳: compare 보고, 통계 모듈
- 설정·지표는 JSON 문자열로 저장하고, 읽을 때 dict 로 바꿔 준다
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from typing import Any

from mps.store.base import Repository, date_to_db, now_db

KINDS: tuple[str, ...] = ("compare", "holdout")


class TrainRunRepository(Repository):
    """학습 실행 기록 CRUD."""

    table = "train_runs"
    key_columns = ("run_id",)
    columns = ("run_id", "created_at", "kind", "mode", "dataset_hash", "config_json", "data_start", "data_end",
               "n_folds", "n_configs_tested", "metrics_json", "model_path", "note")

    def record_run(self, run_id: str, kind: str, mode: str, dataset_hash: str, config: Mapping[str, Any],
                   data_start: dt.date, data_end: dt.date, n_folds: int, n_configs_tested: int,
                   metrics: Mapping[str, Any], model_path: str = "", note: str = "") -> None:
        """실행 한 번을 남긴다. 예외: run_id 가 이미 있으면 StoreError."""
        if kind not in KINDS:
            raise ValueError(f"kind 는 {KINDS} 중 하나여야 합니다: {kind!r}")
        self.create({
            "run_id": run_id, "created_at": now_db(), "kind": kind, "mode": mode, "dataset_hash": dataset_hash,
            "config_json": json.dumps(config, ensure_ascii=False, sort_keys=True, default=str),
            "data_start": date_to_db(data_start), "data_end": date_to_db(data_end), "n_folds": int(n_folds),
            "n_configs_tested": int(n_configs_tested),
            "metrics_json": json.dumps(_finite(metrics), ensure_ascii=False, sort_keys=True),
            "model_path": model_path, "note": note,
        })

    def runs(self, kind: str | None = None) -> list[dict[str, Any]]:
        """실행 기록 (만든 순서). config·metrics 는 dict 로 바꿔 둔다."""
        rows = self.list({"kind": kind} if kind else None, order_by=["created_at", "run_id"])
        for row in rows:
            row["config"] = json.loads(row.pop("config_json"))
            row["metrics"] = json.loads(row.pop("metrics_json"))
        return rows

    def config_count(self) -> int:
        """지금까지 방식 비교로 시험한 (설정 해시, 방식) 조합 수."""
        return int(self.db.query_value(
            "SELECT COUNT(*) FROM (SELECT DISTINCT dataset_hash, mode, config_json FROM train_runs "
            "WHERE kind = 'compare')"))


def _finite(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """JSON 에 못 쓰는 inf·nan 을 문자열로 바꾼다."""
    out: dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
            out[key] = str(value)
        else:
            out[key] = value
    return out
