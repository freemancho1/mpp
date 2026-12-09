"""학습 흐름: 데이터셋 → 후보 방식 → 워크포워드 예측 → 백테스트 → 지표 → 기록(train_runs, backtest_trades).

- 읽는 것: 데이터셋 캐시(<학습 폴더>/dataset). 쓰는 것: train_runs·backtest_trades 테이블, 모델 파일(<학습 폴더>/models)
- 방식 비교(compare): 최종 시험 구간을 뺀 거래일로 워크포워드. 모델 파일은 그 거래일 전체로 다시 학습해 둔다
- 최종 시험(holdout): 고른 실행의 방식·설정으로 최종 시험 구간 전 거래일 전체를 학습해 최종 시험 구간을 한 번 평가한다
  - 같은 데이터셋 설정으로 최종 시험을 두 번 하지 않는다 (여러 번 보면 최종 시험 구간도 고르는 데 쓰인 셈이 된다)
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mps.common.costs import Costs
from mps.common.timeutil import kst, now_kst
from mps.store import Store
from mps.train.backtest import run_backtest
from mps.train.candidates import mode_features, select_candidates
from mps.train.metrics import performance
from mps.train.model import auc, fit_model, walk_forward_predict
from mps.train.settings import Strategy, TrainSettings
from mps.train.split import holdout_days, walk_forward

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    run_id: str
    mode: str
    kind: str
    metrics: dict[str, float]
    n_folds: int
    test_start: dt.date | None
    test_end: dt.date | None


def run_config(strategy: Strategy, settings: TrainSettings) -> dict[str, Any]:
    """실행 기록에 남길 설정 (데이터셋에 들어간 것 + 검증·모델·백테스트)."""
    return {"strategy": asdict(strategy), "train": asdict(settings)}


def evaluate_mode(store: Store, dataset: pd.DataFrame, dataset_hash: str, mode: str, strategy: Strategy,
                  costs: Costs, settings: TrainSettings, slots: list[dt.time], model_dir: Path,
                  note: str = "") -> RunResult:
    """방식 하나를 워크포워드로 평가하고 기록한다 (kind=compare)."""
    days = sorted(dataset["date"].unique())
    folds = walk_forward(days, settings.walk_forward)
    if not folds:
        raise ValueError(f"거래일 {len(days)}일로는 분할을 만들 수 없습니다 "
                         f"(최소 학습 {settings.walk_forward.min_train_days} + embargo + 최종 시험 "
                         f"{settings.walk_forward.holdout_days} 일보다 많아야 한다)")
    candidates = select_candidates(dataset, mode, settings.candidates)
    features = mode_features(mode, strategy)
    predictions = walk_forward_predict(candidates, features, folds, settings.model)
    trades, daily = run_backtest(predictions, strategy, costs, settings.backtest)
    metrics = performance(trades, daily, settings.backtest.trading_capital, strategy.entry.min_win_return)
    metrics.update(auc=auc(predictions), candidates=float(len(candidates)),
                   candidates_per_day=float(len(candidates) / max(len(days), 1)),
                   label_win_rate=float(candidates["label"].mean()) if len(candidates) else float("nan"),
                   approved=float((predictions["exp_ret"] > strategy.entry.min_expected_return).sum()))
    run_id = _run_id(mode, "compare")
    # 모델 파일: 최종 시험 구간 전 거래일 전체로 다시 학습 (다음 단계에서 쓰거나 살펴보는 용도)
    usable = set(days) - set(holdout_days(days, settings.walk_forward))
    model_path = ""
    try:
        model = fit_model(candidates[candidates["date"].isin(usable)], features, settings.model)
        model.save(model_dir / f"{run_id}.joblib")
        model_path = f"models/{run_id}.joblib"
    except ValueError as e:
        log.warning("모델 파일을 만들지 못함: %s", e)
    test_days = [day for fold in folds for day in fold.test_days]
    config = run_config(strategy, settings)
    tested = store.train_runs.config_count() + (0 if _seen(store, dataset_hash, mode, config) else 1)
    with store.db.transaction():
        store.train_runs.record_run(run_id, "compare", mode, dataset_hash, config, min(test_days), max(test_days),
                                    len(folds), tested, metrics, model_path=model_path, note=note)
        store.backtest_trades.upsert_frame(run_id, _with_times(trades, slots))
    metrics["n_configs_tested"] = float(tested)
    return RunResult(run_id, mode, "compare", metrics, len(folds), min(test_days), max(test_days))


def evaluate_holdout(store: Store, dataset: pd.DataFrame, dataset_hash: str, base_run: dict[str, Any],
                     strategy: Strategy, costs: Costs, settings: TrainSettings, slots: list[dt.time],
                     model_dir: Path) -> RunResult:
    """고른 방식 비교 실행(base_run)의 방식으로 최종 시험 구간을 한 번 평가하고 기록한다 (kind=holdout).

    예외: 데이터셋 설정이 base_run 과 다르거나, 같은 데이터셋 설정으로 이미 최종 시험을 했으면 ValueError
    """
    if base_run["dataset_hash"] != dataset_hash:
        raise ValueError("데이터셋 설정이 고른 실행과 다릅니다. 같은 설정으로 다시 비교한 뒤 최종 시험을 하세요")
    if base_run["config"] != _normalized(run_config(strategy, settings)):
        raise ValueError("학습 설정이 고른 실행과 다릅니다 (config/train.yaml·strategy.yaml 을 그 실행 때로 되돌리세요)")
    done = [run for run in store.train_runs.runs("holdout") if run["dataset_hash"] == dataset_hash]
    if done:
        raise ValueError(f"이 데이터셋 설정으로 이미 최종 시험을 했습니다: {done[0]['run_id']}")
    mode = base_run["mode"]
    days = sorted(dataset["date"].unique())
    held = holdout_days(days, settings.walk_forward)
    candidates = select_candidates(dataset, mode, settings.candidates)
    features = mode_features(mode, strategy)
    train = candidates[candidates["date"] < held[0]]
    # 학습 끝과 최종 시험 시작 사이도 embargo 만큼 비운다
    train_days = sorted(train["date"].unique())
    if settings.walk_forward.embargo_days:
        train = train[train["date"].isin(train_days[:-settings.walk_forward.embargo_days])]
    model = fit_model(train, features, settings.model)
    test = candidates[candidates["date"].isin(set(held))]
    predictions = test.join(model.predict(test))
    predictions.insert(0, "fold", -1)
    trades, daily = run_backtest(predictions, strategy, costs, settings.backtest)
    metrics = performance(trades, daily, settings.backtest.trading_capital, strategy.entry.min_win_return)
    metrics.update(auc=auc(predictions), base_run=base_run["run_id"])  # type: ignore[arg-type]
    run_id = _run_id(mode, "holdout")
    model.save(model_dir / f"{run_id}.joblib")
    tested = store.train_runs.config_count()
    with store.db.transaction():
        store.train_runs.record_run(run_id, "holdout", mode, dataset_hash, base_run["config"], held[0], held[-1],
                                    1, tested, metrics, model_path=f"models/{run_id}.joblib",
                                    note=f"base {base_run['run_id']}")
        store.backtest_trades.upsert_frame(run_id, _with_times(trades, slots))
    return RunResult(run_id, mode, "holdout", metrics, 1, held[0], held[-1])


def _seen(store: Store, dataset_hash: str, mode: str, config: dict[str, Any]) -> bool:
    """같은 (데이터셋 설정, 방식, 설정) 조합을 이미 비교했는지 (시험한 설정 수를 늘리지 않으려고)."""
    wanted = _normalized(config)
    return any(run["dataset_hash"] == dataset_hash and run["mode"] == mode and run["config"] == wanted
               for run in store.train_runs.runs("compare"))


def _normalized(config: dict[str, Any]) -> dict[str, Any]:
    """DB 에 저장된 JSON 과 비교할 수 있게 같은 방식으로 직렬화했다가 되읽는다 (튜플 → 목록, 시각 → 문자열)."""
    return json.loads(json.dumps(config, sort_keys=True, default=str))


def _run_id(mode: str, kind: str) -> str:
    """실행 id: 시각(KST, 마이크로초) + 종류 + 방식. 같은 초에 여러 번 돌려도 겹치지 않게"""
    return f"{now_kst():%Y%m%d-%H%M%S-%f}-{kind}-{mode}"


def _with_times(trades: pd.DataFrame, slots: list[dt.time]) -> pd.DataFrame:
    """거래 표에 진입·청산 분봉 시작 시각(KST)을 붙인다."""
    frame = trades.copy()
    if frame.empty:
        return frame.assign(entry_ts=pd.Series(dtype=object), exit_ts=pd.Series(dtype=object))
    frame["entry_ts"] = [pd.Timestamp(kst(day, slots[int(slot)])) for day, slot in zip(frame["date"],
                                                                                       frame["entry_slot"])]
    frame["exit_ts"] = [pd.Timestamp(kst(day, slots[int(slot)])) for day, slot in zip(frame["date"],
                                                                                      frame["exit_slot"])]
    return frame
