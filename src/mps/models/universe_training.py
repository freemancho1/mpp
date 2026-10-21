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
    d = read_config("universe.yaml", config_dir)
    try:
        s = d["dataset"]
        out = DatasetSettings(sample_every_minutes=int(s["sample_every_minutes"]),
                              basis_break_tolerance=float(s["basis_break_tolerance"]),
                              index_symbol=str(s["index_symbol"]))
    except KeyError as e:
        raise ConfigError(f"universe.yaml dataset 에 필수 항목이 없습니다: {e}") from e
    if out.sample_every_minutes <= 0 or not 0 < out.basis_break_tolerance < 1:
        raise ConfigError("dataset 값이 잘못되었습니다")
    return out


def placebo_labels(ds: pd.DataFrame, seed: int) -> pd.DataFrame:
    """라벨·순수익률 쌍을 표본끼리 무작위로 섞은 사본 (피처·시각은 그대로)."""
    perm = np.random.default_rng(seed).permutation(len(ds))
    out = ds.copy()
    out[["label", "net_ret"]] = ds[["label", "net_ret"]].to_numpy()[perm]
    return out


def evaluate_walk_forward(ds: pd.DataFrame, days: list[pd.Timestamp], cols: list[str], spec: object, wf: object,
                          min_exp: float) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """날짜 기준 워크포워드 (같은 날짜의 모든 종목은 같은 쪽). 반환: (표본 외 예측, 분할별 지표)."""
    preds, metrics = [], []
    for fold in walk_forward_folds(ds, days, wf):  # type: ignore[arg-type]
        train, test = ds.iloc[fold.train_idx], ds.iloc[fold.test_idx]
        p = MetaModel(spec, cols).fit(train).predict(test)  # type: ignore[arg-type]
        preds.append(pd.concat([test[["symbol", "day", "end_ts", "label", "net_ret"]].reset_index(drop=True),
                                p.reset_index(drop=True)], axis=1).assign(fold=fold.number))
        m: dict[str, object] = fold_metrics(test.reset_index(drop=True), p.reset_index(drop=True), min_exp)
        m.update({"fold": fold.number, "n_train": int(len(train)),
                  "test_days": [str(fold.test_days[0].date()), str(fold.test_days[-1].date())]})
        metrics.append(m)
    oos = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    return oos, metrics


def _auc(y: pd.Series, p: pd.Series) -> float:
    return float(roc_auc_score(y, p)) if y.nunique() == 2 else float("nan")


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
    spec, wf = load_model_config(config_dir)
    if train_days is not None:
        wf = dataclasses.replace(wf, train_days=train_days)
    if test_days is not None:
        wf = dataclasses.replace(wf, test_days=test_days, step_days=test_days)
    dset = load_dataset_settings(config_dir)
    version = version or new_version() + ("-placebo" if placebo else "")

    uni_root = paths["universe"]
    snap = snapshot or sorted(p.name for p in uni_root.iterdir() if p.is_dir())[-1]
    monthly = pd.read_csv(uni_root / snap / "monthly.csv", dtype={"symbol": str})
    symbols = sorted(set(monthly["symbol"])) + [dset.index_symbol]
    minute_days = storage.list_dates(paths["raw_minute"])
    log.info("분봉 %d일 읽기 (종목 %d)", len(minute_days), len(symbols))
    bars, mdaily, dropped = load_minute_bars(paths["raw_minute"], minute_days, calendar, symbols)
    snap_day = pd.Timestamp(snap).date()
    adj = snapshot_daily_close(pd.concat([pd.read_parquet(p) for p in storage.date_parts(paths["raw_daily"], snap_day)],
                                         ignore_index=True))
    ds, rep = build_universe_dataset(bars, mdaily, adj, monthly, strategy, costs, limits, calendar,
                                     dset.sample_every_minutes, dset.index_symbol, dset.basis_break_tolerance)
    log.info("표본 %d (종목 %d, 시점 %d, 미완료 %d, 체결 불가 %d, 기준 변경 %d건)", len(ds), rep.symbols,
             rep.samples, rep.censored, rep.illiquid, len(rep.basis_breaks))
    if placebo and len(ds):
        ds = placebo_labels(ds, seed)

    feat_dir = paths["features"] / version
    feat_dir.mkdir(parents=True, exist_ok=False)
    ds.to_parquet(feat_dir / "dataset.parquet", index=False)

    cols = minute_feature_columns(strategy)
    days = sorted(pd.to_datetime(bars["day"]).unique()) if len(bars) else []
    oos, metrics = (evaluate_walk_forward(ds, list(days), cols, spec, wf, strategy.entry.min_expected_return)
                    if len(ds) else (pd.DataFrame(), []))

    model_dir = paths["models"] / version
    model_dir.mkdir(parents=True, exist_ok=False)
    oos.to_parquet(model_dir / "oos_predictions.parquet", index=False)
    summary: dict[str, object] = {
        "version": version, "snapshot": snap, "placebo": placebo, "seed": seed, "n_configs_tested": n_configs_tested,
        "n_minute_days": len(minute_days), "n_days_with_bars": len(days), "n_symbols": rep.symbols,
        "n_samples": rep.samples, "n_labeled": len(ds), "n_censored": rep.censored, "n_illiquid": rep.illiquid,
        "n_dropped_no_first_bar": int(sum(len(v) for v in dropped.values())), "basis_breaks": rep.basis_breaks,
        "walk_forward": dataclasses.asdict(wf), "n_folds": len(metrics),
        "label_win_rate": float(ds["label"].mean()) if len(ds) else float("nan"),
        "mean_net_ret": float(ds["net_ret"].mean()) if len(ds) else float("nan"),
    }
    if not oos.empty:
        ok = oos["exp_ret"] > strategy.entry.min_expected_return
        focus = oos[oos["symbol"] == "005930"]
        summary.update({
            "oos_n": int(len(oos)), "oos_auc": _auc(oos["label"], oos["p_win"]),
            "oos_mean_ret_all": float(oos["net_ret"].mean()), "oos_n_approved": int(ok.sum()),
            "oos_mean_ret_approved": float(oos.loc[ok, "net_ret"].mean()) if ok.any() else float("nan"),
            "oos_005930_n": int(len(focus)),
            "oos_005930_auc": _auc(focus["label"], focus["p_win"]) if len(focus) else float("nan"),
        })
    with (model_dir / "folds.json").open("x", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    with (model_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    if not placebo and len(ds):
        MetaModel(spec, cols).fit(ds).save(model_dir / "final", extra={"version": version, "snapshot": snap})  # type: ignore[arg-type]
    return summary
