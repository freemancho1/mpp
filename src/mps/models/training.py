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
    y = test["label"].to_numpy()
    r = test["net_ret"].to_numpy()
    ok = pred["exp_ret"].to_numpy() > min_exp_ret
    auc = float(roc_auc_score(y, pred["p_win"])) if len(np.unique(y)) == 2 else float("nan")
    return {
        "n_test": int(len(y)),
        "auc": auc,
        "base_rate": float(y.mean()),
        "mean_ret_all": float(r.mean()),
        "n_approved": int(ok.sum()),
        "mean_ret_approved": float(r[ok].mean()) if ok.any() else float("nan"),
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
    spec, wf = load_model_config(config_dir)
    symbols = [s.code for s in load_symbols(config_dir)]
    version = version or new_version()

    features = build_features(paths, symbols, calendar, strategy)
    events = build_event_dataset(features, strategy, costs, calendar)
    feat_dir = paths["features"] / version
    feat_dir.mkdir(parents=True, exist_ok=False)
    features.to_parquet(feat_dir / "features.parquet", index=False)
    events.to_parquet(feat_dir / "events.parquet", index=False)

    cols = model_columns(strategy)
    days = sorted(pd.to_datetime(features["day"]).unique())
    folds = walk_forward_folds(events, list(days), wf)
    min_exp = strategy.entry.min_expected_return

    preds, metrics = [], []
    for fold in folds:
        train, test = events.iloc[fold.train_idx], events.iloc[fold.test_idx]
        model = MetaModel(spec, cols).fit(train)
        p = model.predict(test)
        preds.append(pd.concat([test[["row", "symbol", "day", "end_ts", "setup"]], p], axis=1)
                     .assign(fold=fold.number))
        m = fold_metrics(test, p, min_exp)
        m.update({"fold": fold.number, "n_train": int(len(train)),
                  "train_days": [str(d.date()) for d in fold.train_days],
                  "test_days": [str(d.date()) for d in fold.test_days]})
        metrics.append(m)

    model_dir = paths["models"] / version
    model_dir.mkdir(parents=True, exist_ok=False)
    oos = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    oos.to_parquet(model_dir / "oos_predictions.parquet", index=False)
    with (model_dir / "folds.json").open("x", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)

    final = MetaModel(spec, cols).fit(events)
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
        merged = oos.merge(events[["end_ts", "setup", "label", "net_ret"]], on=["end_ts", "setup"])
        ok = merged["exp_ret"] > min_exp
        summary.update({
            "oos_auc": float(roc_auc_score(merged["label"], merged["p_win"])) if merged["label"].nunique() == 2
            else float("nan"),
            "oos_mean_ret_all": float(merged["net_ret"].mean()),
            "oos_n_approved": int(ok.sum()),
            "oos_mean_ret_approved": float(merged.loc[ok, "net_ret"].mean()) if ok.any() else float("nan"),
        })
    return summary
