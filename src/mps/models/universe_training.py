"""학습 종목군 KIS 분봉으로 진입 모델(HGB 기준선)을 워크포워드 학습한다.

입력 (데이터 루트, 실데이터)
- raw/minute/<날짜>/ : KIS 1분봉
- raw/daily/<스냅숏>/ : 수정주가 일봉 (가격 기준 변경일 판정에만 쓴다)
- universe/<스냅숏>/monthly.csv : 월별 학습 종목군

산출물
- features/<version>/dataset.parquet : 표본 (이벤트 + 라벨 + 피처)
- models/<version>/folds.json, oos_predictions.parquet, summary.json
- models/<version>/final/ : 전체 표본으로 학습한 모델 (위약 실행이면 저장하지 않는다)

위약(placebo) 실행: 라벨·순수익률 쌍을 표본끼리 무작위로 섞어 같은 절차를 돌린다. 표본 외 AUC 가 0.5 근처가 아니면
절차 어딘가에 미래 정보가 새고 있다는 뜻이다
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mps.collect import storage
from mps.common.calendar import TradingCalendar
from mps.common.config import (
    ConfigError,
    ModelSpec,
    WalkForward,
    load_costs,
    load_model_config,
    load_paths,
    load_risk_limits,
    load_strategy,
    read_config,
)
from mps.features.adjust import snapshot_daily_close
from mps.features.minute_bars import load_minute_bars
from mps.features.universe_dataset import build_universe_dataset, minute_feature_columns
from mps.models.meta import MetaModel
from mps.models.training import fold_metrics, new_version
from mps.models.validation import walk_forward_folds

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSettings:
    """config/universe.yaml dataset."""

    sample_every_minutes: int
    basis_break_tolerance: float
    index_symbol: str


def load_dataset_settings(config_dir: Path | None = None) -> DatasetSettings:
    """universe.yaml 의 dataset 을 읽는다. 검증: 간격 양수, 허용치 0~1."""
    data = read_config("universe.yaml", config_dir)
    try:
        dataset_cfg = data["dataset"]
        settings = DatasetSettings(sample_every_minutes=int(dataset_cfg["sample_every_minutes"]),
                                   basis_break_tolerance=float(dataset_cfg["basis_break_tolerance"]),
                                   index_symbol=str(dataset_cfg["index_symbol"]))
    except KeyError as e:
        raise ConfigError(f"universe.yaml dataset 에 필수 항목이 없습니다: {e}") from e
    if settings.sample_every_minutes <= 0 or not 0 < settings.basis_break_tolerance < 1:
        raise ConfigError("dataset 값이 잘못되었습니다")
    return settings


def placebo_labels(dataset: pd.DataFrame, seed: int) -> pd.DataFrame:
    """라벨·순수익률 쌍을 표본끼리 무작위로 섞은 사본 (피처·시각은 그대로)."""
    # 라벨과 수익률은 같이 움직여야 한다 (승리 라벨에 손실 수익률이 붙으면 기대수익 계산이 어긋난다)
    permutation = np.random.default_rng(seed).permutation(len(dataset))
    shuffled = dataset.copy()
    shuffled[["label", "net_ret"]] = dataset[["label", "net_ret"]].to_numpy()[permutation]
    return shuffled


def evaluate_walk_forward(dataset: pd.DataFrame, days: list[pd.Timestamp], columns: list[str], spec: ModelSpec,
                          walk_forward: WalkForward,
                          min_exp_ret: float) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """날짜 기준 워크포워드 (같은 날짜의 모든 종목은 같은 쪽). 반환: (표본 외 예측, 분할별 지표)."""
    predictions, metrics = [], []
    for fold in walk_forward_folds(dataset, days, walk_forward):
        train = dataset.iloc[fold.train_idx]
        test = dataset.iloc[fold.test_idx].reset_index(drop=True)
        # 그 분할의 학습 구간만으로 새로 학습하고 다음 검증 구간을 예측한다
        fold_prediction = MetaModel(spec, columns).fit(train).predict(test)
        predictions.append(pd.concat([test[["symbol", "day", "end_ts", "label", "net_ret"]], fold_prediction], axis=1)
                           .assign(fold=fold.number))
        fold_metric: dict[str, object] = dict(fold_metrics(test, fold_prediction, min_exp_ret))
        fold_metric.update({"fold": fold.number, "n_train": int(len(train)),
                            "test_days": [str(fold.test_days[0].date()), str(fold.test_days[-1].date())]})
        metrics.append(fold_metric)
    oos_predictions = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    return oos_predictions, metrics


def _auc(labels: pd.Series, p_win: pd.Series) -> float:
    """AUC. 승·패 중 하나만 있으면 계산할 수 없어 NaN."""
    return float(roc_auc_score(labels, p_win)) if labels.nunique() == 2 else float("nan")


def run_universe_training(snapshot: str | None = None, version: str | None = None, placebo: bool = False,
                          seed: int = 0, train_days: int | None = None, test_days: int | None = None,
                          n_configs_tested: int = 1, config_dir: Path | None = None) -> dict[str, object]:
    """실데이터 진입 모델 학습. 반환: 요약 dict (summary.json 과 같다).

    입력: snapshot (universe·일봉 스냅숏 날짜, None 이면 가장 최근), placebo (위약 실행), seed,
          train_days·test_days (워크포워드 길이 덮어쓰기. 데이터가 적을 때 파이프라인 확인용),
          n_configs_tested (이 결과까지 시험한 설정 수, 기록만 한다)
    """
    paths = load_paths(config_dir)
    calendar = TradingCalendar.from_config(config_dir)
    strategy, costs, limits = load_strategy(config_dir), load_costs(config_dir), load_risk_limits(config_dir)
    spec, walk_forward = load_model_config(config_dir)
    # 데이터가 적을 때(백필 중) 파이프라인만 확인하려고 분할 길이를 줄일 수 있다
    if train_days is not None:
        walk_forward = dataclasses.replace(walk_forward, train_days=train_days)
    if test_days is not None:
        walk_forward = dataclasses.replace(walk_forward, test_days=test_days, step_days=test_days)
    dataset_settings = load_dataset_settings(config_dir)
    version = version or new_version() + ("-placebo" if placebo else "")

    # 1) 종목군: 가장 최근(또는 지정한) 스냅숏의 월별 구성
    universe_root = paths["universe"]
    snapshot = snapshot or sorted(path.name for path in universe_root.iterdir() if path.is_dir())[-1]
    monthly = pd.read_csv(universe_root / snapshot / "monthly.csv", dtype={"symbol": str})
    symbols = sorted(set(monthly["symbol"])) + [dataset_settings.index_symbol]

    # 2) 받은 분봉 전체 → 학습용 분봉·일봉 요약
    minute_days = storage.list_dates(paths["raw_minute"])
    log.info("분봉 %d일 읽기 (종목 %d)", len(minute_days), len(symbols))
    bars, minute_daily, dropped = load_minute_bars(paths["raw_minute"], minute_days, calendar, symbols)

    # 3) 수정주가 일봉 (분할·병합 날 찾기에만 쓴다)
    snapshot_day = pd.Timestamp(snapshot).date()
    snapshot_parts = storage.date_parts(paths["raw_daily"], snapshot_day)
    adjusted_close = snapshot_daily_close(pd.concat([pd.read_parquet(path) for path in snapshot_parts],
                                                    ignore_index=True))

    # 4) 표본·피처·라벨
    dataset, report = build_universe_dataset(bars, minute_daily, adjusted_close, monthly, strategy, costs, limits,
                                             calendar, dataset_settings.sample_every_minutes,
                                             dataset_settings.index_symbol, dataset_settings.basis_break_tolerance)
    log.info("표본 %d (종목 %d, 시점 %d, 미완료 %d, 체결 불가 %d, 기준 변경 %d건)", len(dataset), report.symbols,
             report.samples, report.censored, report.illiquid, len(report.basis_breaks))
    # 위약: 라벨을 섞어 "배울 것이 없는" 데이터로 같은 절차를 돌린다 (AUC ≈ 0.5 여야 정상)
    if placebo and len(dataset):
        dataset = placebo_labels(dataset, seed)

    feature_dir = paths["features"] / version
    feature_dir.mkdir(parents=True, exist_ok=False)
    dataset.to_parquet(feature_dir / "dataset.parquet", index=False)

    # 5) 날짜 기준 워크포워드
    columns = minute_feature_columns(strategy)
    days = sorted(pd.to_datetime(bars["day"]).unique()) if len(bars) else []
    min_exp_ret = strategy.entry.min_expected_return
    if len(dataset):
        oos_predictions, metrics = evaluate_walk_forward(dataset, list(days), columns, spec, walk_forward, min_exp_ret)
    else:
        oos_predictions, metrics = pd.DataFrame(), []

    # 6) 저장과 요약
    model_dir = paths["models"] / version
    model_dir.mkdir(parents=True, exist_ok=False)
    oos_predictions.to_parquet(model_dir / "oos_predictions.parquet", index=False)
    summary: dict[str, object] = {
        "version": version, "snapshot": snapshot, "placebo": placebo, "seed": seed,
        "n_configs_tested": n_configs_tested,
        "n_minute_days": len(minute_days), "n_days_with_bars": len(days), "n_symbols": report.symbols,
        "n_samples": report.samples, "n_labeled": len(dataset), "n_censored": report.censored,
        "n_illiquid": report.illiquid,
        "n_dropped_no_first_bar": int(sum(len(symbols_dropped) for symbols_dropped in dropped.values())),
        "basis_breaks": report.basis_breaks,
        "walk_forward": dataclasses.asdict(walk_forward), "n_folds": len(metrics),
        "label_win_rate": float(dataset["label"].mean()) if len(dataset) else float("nan"),
        "mean_net_ret": float(dataset["net_ret"].mean()) if len(dataset) else float("nan"),
    }
    if not oos_predictions.empty:
        approved = oos_predictions["exp_ret"] > min_exp_ret
        # 매매 종목(005930) 만 따로: 학습 종목군 전체 성적과 매매 종목 성적은 다를 수 있다
        focus = oos_predictions[oos_predictions["symbol"] == "005930"]
        summary.update({
            "oos_n": int(len(oos_predictions)), "oos_auc": _auc(oos_predictions["label"], oos_predictions["p_win"]),
            "oos_mean_ret_all": float(oos_predictions["net_ret"].mean()), "oos_n_approved": int(approved.sum()),
            "oos_mean_ret_approved": (float(oos_predictions.loc[approved, "net_ret"].mean()) if approved.any()
                                      else float("nan")),
            "oos_005930_n": int(len(focus)),
            "oos_005930_auc": _auc(focus["label"], focus["p_win"]) if len(focus) else float("nan"),
        })
    with (model_dir / "folds.json").open("x", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=1)
    with (model_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=1, default=str)
    # 최종 모델: 전체 표본으로 학습 (위약 실행은 쓸모가 없어 저장하지 않는다)
    if not placebo and len(dataset):
        MetaModel(spec, columns).fit(dataset).save(model_dir / "final", extra={"version": version,
                                                                             "snapshot": snapshot})
    return summary
