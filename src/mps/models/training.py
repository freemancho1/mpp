"""학습 실행: raw → 피처 → 이벤트 데이터셋 → 워크포워드 검증 → 최종 모델 저장.

산출물 (데이터셋 기준 폴더 아래)
- features/<version>/features.parquet : 분봉 피처 (백테스트·리플레이 비교용)
- features/<version>/events.parquet   : 이벤트 데이터셋 (피처 + 라벨)
- models/<version>/oos_predictions.parquet : 분할별 검증 구간 예측 (표본 외)
- models/<version>/folds.json         : 분할별 지표
- models/<version>/final/             : 전체 데이터로 학습한 최종 모델 (리플레이·이후 운영용)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from mps.common.calendar import TradingCalendar
from mps.common.config import (
    REAL,
    SYNTHETIC,
    load_costs,
    load_model_config,
    load_paths,
    load_strategy,
    load_symbols,
)
from mps.common.timeutil import now_kst
from mps.features.dataset import build_event_dataset, build_features, model_columns
from mps.models.meta import MetaModel
from mps.models.validation import walk_forward_folds


def new_version() -> str:
    """KST 기준 버전 이름 (YYYYMMDD-HHMMSS)."""
    return now_kst().strftime("%Y%m%d-%H%M%S")


def fold_metrics(test: pd.DataFrame, pred: pd.DataFrame, min_exp_ret: float) -> dict[str, float]:
    """검증 구간 지표. 수익률은 이벤트당 평균 순수익률(소수)."""
    labels = test["label"].to_numpy()
    net_returns = test["net_ret"].to_numpy()
    # 기대수익률이 진입 기준을 넘는 표본 = 실제로 진입했을 표본
    approved = pred["exp_ret"].to_numpy() > min_exp_ret
    # AUC 는 승·패가 둘 다 있어야 계산된다
    auc = float(roc_auc_score(labels, pred["p_win"])) if len(np.unique(labels)) == 2 else float("nan")
    return {
        "n_test": int(len(labels)),
        "auc": auc,                                        # 승패 구분력 (0.5 = 동전 던지기)
        "base_rate": float(labels.mean()),                 # 검증 구간 실제 승률
        "mean_ret_all": float(net_returns.mean()),         # 모든 표본에 진입했다면 평균 수익률
        "n_approved": int(approved.sum()),
        "mean_ret_approved": float(net_returns[approved].mean()) if approved.any() else float("nan"),
    }


def oos_summary(oos: pd.DataFrame, events: pd.DataFrame, min_exp_ret: float) -> dict[str, object]:
    """분할별 표본 외 예측을 모아 전체 지표를 낸다.

    입력: oos (symbol, end_ts, setup, p_win, exp_ret), events (symbol, end_ts, setup, label, net_ret)
    예측과 라벨은 (종목, 결정 시각, 셋업) 으로 붙인다. 종목을 빼면 여러 종목의 같은 시각 표본이 서로 곱으로 붙는다
    """
    merged = oos.merge(events[["symbol", "end_ts", "setup", "label", "net_ret"]], on=["symbol", "end_ts", "setup"])
    approved = merged["exp_ret"] > min_exp_ret
    return {
        "oos_auc": (float(roc_auc_score(merged["label"], merged["p_win"])) if merged["label"].nunique() == 2
                    else float("nan")),
        "oos_mean_ret_all": float(merged["net_ret"].mean()),
        "oos_n_approved": int(approved.sum()),
        "oos_mean_ret_approved": float(merged.loc[approved, "net_ret"].mean()) if approved.any() else float("nan"),
    }


def run_training(
    variant: str | None = None,
    config_dir: Path | None = None,
    version: str | None = None,
    dataset: str = SYNTHETIC,
) -> dict[str, object]:
    """학습 전체를 실행하고 요약을 반환한다.

    입력: variant (synthetic 실행 폴더 이름), config_dir, version (None 이면 시각으로 만든다), dataset
    출력: 요약 dict (버전, 경로, 이벤트 수, 분할 수, 표본 외 지표)
    """
    paths = load_paths(config_dir, dataset=dataset, variant=variant if dataset != REAL else None)
    calendar = TradingCalendar.from_config(config_dir)
    strategy = load_strategy(config_dir)
    costs = load_costs(config_dir)
    spec, walk_forward = load_model_config(config_dir)
    symbols = [symbol.code for symbol in load_symbols(config_dir)]
    version = version or new_version()

    # 1) raw → 분봉 → 피처, 셋업 이벤트 + 라벨
    features = build_features(paths, symbols, calendar, strategy)
    events = build_event_dataset(features, strategy, costs, calendar)
    # 2) 중간 산출물 저장 (같은 버전 이름이면 실패 → 덮어쓰지 않는다)
    feature_dir = paths["features"] / version
    feature_dir.mkdir(parents=True, exist_ok=False)
    features.to_parquet(feature_dir / "features.parquet", index=False)
    events.to_parquet(feature_dir / "events.parquet", index=False)

    columns = model_columns(strategy)
    days = sorted(pd.to_datetime(features["day"]).unique())
    folds = walk_forward_folds(events, list(days), walk_forward)
    min_exp_ret = strategy.entry.min_expected_return

    # 3) 워크포워드: 분할마다 그 학습 구간만으로 새로 학습하고 다음 검증 구간을 예측한다
    predictions, metrics = [], []
    for fold in folds:
        train, test = events.iloc[fold.train_idx], events.iloc[fold.test_idx]
        model = MetaModel(spec, columns).fit(train)
        fold_prediction = model.predict(test)
        predictions.append(pd.concat([test[["row", "symbol", "day", "end_ts", "setup"]], fold_prediction], axis=1)
                           .assign(fold=fold.number))
        fold_metric = fold_metrics(test, fold_prediction, min_exp_ret)
        fold_metric.update({"fold": fold.number, "n_train": int(len(train)),
                            "train_days": [str(day.date()) for day in fold.train_days],
                            "test_days": [str(day.date()) for day in fold.test_days]})
        metrics.append(fold_metric)

    # 4) 표본 외 예측(백테스트가 쓴다)과 분할별 지표 저장
    model_dir = paths["models"] / version
    model_dir.mkdir(parents=True, exist_ok=False)
    oos = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    oos.to_parquet(model_dir / "oos_predictions.parquet", index=False)
    with (model_dir / "folds.json").open("x", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=1)

    # 5) 최종 모델: 전체 이벤트로 학습 (리플레이·이후 운영용. 성적 평가에는 쓰지 않는다)
    final = MetaModel(spec, columns).fit(events)
    final.save(model_dir / "final", extra={"version": version, "variant": variant, "n_folds": len(folds)})

    summary: dict[str, object] = {
        "version": version,
        "base": str(paths.base),
        "n_days": len(days),
        "n_events": int(len(events)),
        "n_censored": int(events.attrs.get("n_censored", 0)),  # 데이터 끝까지 완료되지 않아 뺀 이벤트
        "median_holding_days": float(events["holding_days"].median()) if len(events) else float("nan"),
        "n_folds": len(folds),
    }
    if not oos.empty:
        summary.update(oos_summary(oos, events, min_exp_ret))
    return summary
