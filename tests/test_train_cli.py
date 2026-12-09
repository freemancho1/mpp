"""scripts/train.py 를 처음부터 끝까지: dataset → run (A·B·C) → compare → holdout (한 번만).

임시 데이터 루트(conftest 가 MPP_DATA_ROOT 를 바꾼다)의 DB 에 작은 가짜 분봉·일봉·종목군을 넣고 돌린다.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from mps.common.config import load_market, load_paths
from mps.common.timeutil import kst
from mps.store import open_store
from mps.train.data import session_slots
from mps.train.settings import load_train_settings

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
DAYS = list(pd.bdate_range("2026-03-02", periods=30).date)
SYMBOLS = ("005930", "000660", "035420", "069500")
MEMBERS = ("005930", "000660", "035420")


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("train_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def seed() -> None:
    rng = np.random.default_rng(11)
    slots = session_slots(load_market())
    with open_store() as store:
        daily_days = list(pd.bdate_range(end=DAYS[-1], periods=90).date)
        for symbol in SYMBOLS:
            close = 20_000.0
            rows = []
            for day in daily_days:
                close *= float(np.exp(rng.normal(0, 0.02)))
                rows.append({"symbol": symbol, "date": day, "open": round(close), "high": round(close * 1.02),
                             "low": round(close * 0.98), "close": round(close), "volume": 1, "value": 1})
            store.daily_bars.upsert_frame(pd.DataFrame(rows), adjusted=True)
            price = 20_000.0
            for day in [dt.date(2026, 2, 27), *DAYS]:
                path = price * np.exp(np.cumsum(rng.normal(0, 0.003, len(slots))))
                price = float(path[-1])
                frame = pd.DataFrame({
                    "symbol": symbol, "ts": [pd.Timestamp(kst(day, wall)) for wall in slots],
                    "open": np.r_[path[0], path[:-1]].round().astype(int), "close": path.round().astype(int),
                    "volume": rng.integers(100, 5_000, len(slots))})
                frame["high"] = frame[["open", "close"]].max(axis=1) + 20
                frame["low"] = frame[["open", "close"]].min(axis=1) - 20
                frame["acml_value"] = (frame["close"] * frame["volume"]).cumsum()
                store.minute_bars.upsert_frame(frame)
        for month_start in (dt.date(2026, 3, 2), dt.date(2026, 4, 1)):
            store.universe.replace_month(month_start, pd.DataFrame({
                "symbol": list(MEMBERS), "rank": [1, 2, 3], "avg_value": 1, "last_close": 1}))


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = load_script()
    settings = load_train_settings()
    small = dataclasses.replace(
        settings,
        walk_forward=dataclasses.replace(settings.walk_forward, min_train_days=10, test_days=5, holdout_days=5),
        model=dataclasses.replace(settings.model, params={**settings.model.params, "max_iter": 20,
                                                          "min_samples_leaf": 20}))
    # 작은 가짜 데이터에 맞춰 분할·모델 크기만 줄인다 (나머지 설정은 저장소 config 그대로)
    monkeypatch.setattr(module, "load_train_settings", lambda: small)
    return module


def test_full_flow(script: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    seed()
    assert script.main(["dataset"]) == 0
    out = capsys.readouterr().out
    assert "2026-03: built" in out and "라벨 요약" in out
    assert (load_paths().train_dir / "dataset" / "2026-03.parquet").is_file()
    assert script.main(["dataset"]) == 0
    assert "2026-03: skipped" in capsys.readouterr().out

    assert script.main(["run", "--mode", "all"]) == 0
    with open_store() as store:
        runs = store.train_runs.runs("compare")
        assert [run["mode"] for run in runs] == ["A", "B", "C"]
        assert [run["n_configs_tested"] for run in runs] == [1, 2, 3]
        assert all((load_paths().train_dir / run["model_path"]).is_file() for run in runs)
        holdout_start = DAYS[-5]
        assert all(dt.date.fromisoformat(run["data_end"]) < holdout_start for run in runs)
        base = runs[1]["run_id"]
    # 같은 설정으로 다시 돌려도 시험한 설정 수는 늘지 않는다
    assert script.main(["run", "--mode", "B"]) == 0
    with open_store() as store:
        assert store.train_runs.runs("compare")[-1]["n_configs_tested"] == 3

    capsys.readouterr()
    assert script.main(["compare"]) == 0
    out = capsys.readouterr().out
    assert "[A]" in out and "[C]" in out and "시험한 설정 수(누적): 3" in out

    assert script.main(["holdout", "--run", base]) == 0
    with open_store() as store:
        held = store.train_runs.runs("holdout")
        assert len(held) == 1 and held[0]["data_start"] == DAYS[-5].isoformat()
        trades = store.backtest_trades.read_frame(held[0]["run_id"])
        assert trades.empty or (trades["date"] >= DAYS[-5]).all()
    # 최종 시험은 데이터셋 설정마다 한 번만
    assert script.main(["holdout", "--run", base]) == 1
    assert "이미 최종 시험" in capsys.readouterr().out


def test_run_without_dataset(script: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    assert script.main(["run", "--mode", "A"]) == 1
    assert "dataset 을 먼저" in capsys.readouterr().out
