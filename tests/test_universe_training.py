"""실데이터 진입 모델 학습 절차를 가짜 분봉으로 끝까지 돌려 본다 (임시 데이터 루트)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mps.collect import storage
from mps.common.config import load_paths
from mps.common.timeutil import kst, to_epoch_ns
from mps.models.universe_training import placebo_labels, run_universe_training
from tests.test_universe_dataset import DAYS, INDEX, SYMS, _day_minutes

SNAP = "2026-04-20"


@pytest.fixture
def data_root(_isolate_data_root: Path) -> Path:
    paths = load_paths()
    rng = np.random.default_rng(3)
    last = {s: 10000 + 2000 * k for k, s in enumerate([*SYMS, INDEX])}
    for day in DAYS:
        m = pd.concat([_day_minutes(s, day, rng, last[s]) for s in [*SYMS, INDEX]], ignore_index=True)
        storage.append_date_part(m, paths["raw_minute"], day)
        last = {s: int(g["close"].iloc[-1]) for s, g in m.groupby("symbol")}
    # 수정주가 스냅숏: 분봉 종가와 같게 (기준 변경 없음)
    rows = []
    for day in DAYS:
        for s, g in storage.read_date(paths["raw_minute"], day).groupby("symbol"):
            rows.append({"ts": to_epoch_ns(kst(day, dt.time(15, 30))), "symbol": s, "open": 1, "high": 1, "low": 1,
                         "close": int(g["close"].iloc[-1]), "volume": 1, "value": 1, "adjusted": True})
    storage.append_date_part(pd.DataFrame(rows), paths["raw_daily"], dt.date.fromisoformat(SNAP))
    u = paths["universe"] / SNAP
    u.mkdir(parents=True)
    pd.DataFrame({"month": ["2026-03-02"] * 3, "symbol": SYMS, "rank": [1, 2, 3], "avg_value": [3, 2, 1]}) \
        .to_csv(u / "monthly.csv", index=False)
    return _isolate_data_root


def test_training_runs_end_to_end_and_saves(data_root: Path) -> None:
    s = run_universe_training(version="t1", train_days=8, test_days=4)
    paths = load_paths()
    assert s["n_labeled"] > 0 and s["n_folds"] >= 1 and s["n_symbols"] == 3
    assert (paths["models"] / "t1" / "final" / "model.pkl").exists()
    assert json.loads((paths["models"] / "t1" / "summary.json").read_text())["oos_n"] == s["oos_n"]
    assert pd.read_parquet(paths["features"] / "t1" / "dataset.parquet").shape[0] == s["n_labeled"]


def test_placebo_does_not_save_final_model(data_root: Path) -> None:
    s = run_universe_training(version="p1", placebo=True, train_days=8, test_days=4)
    assert s["placebo"] and not (load_paths()["models"] / "p1" / "final").exists()


def test_placebo_labels_keep_pairs_and_features() -> None:
    ds = pd.DataFrame({"label": [1, 0, 0, 1, 0], "net_ret": [0.02, -0.01, -0.02, 0.03, -0.03], "x": range(5)})
    p = placebo_labels(ds, seed=1)
    assert sorted(zip(p["label"], p["net_ret"])) == sorted(zip(ds["label"], ds["net_ret"]))
    assert p["x"].tolist() == list(range(5))
