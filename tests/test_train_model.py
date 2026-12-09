"""train/split.py 와 train/model.py: 분할 겹침·embargo·최종 시험 격리, 학습 구간만으로 정한 자르기, 예측 누출."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from mps.train.model import EntryModel, auc, fit_model, walk_forward_predict
from mps.train.settings import load_train_settings
from mps.train.split import holdout_days, walk_forward

DAYS = list(pd.bdate_range("2026-01-05", periods=150).date)


def params(**changes):
    settings = load_train_settings()
    return dataclasses.replace(settings.walk_forward, **changes)


def test_folds_are_ordered_with_embargo_and_holdout() -> None:
    p = params(min_train_days=60, test_days=20, embargo_days=1, holdout_days=40)
    folds = walk_forward(DAYS, p)
    held = set(holdout_days(DAYS, p))
    assert len(held) == 40 and min(held) > max(day for f in folds for day in f.test_days)
    covered: list[dt.date] = []
    for fold in folds:
        assert max(fold.train_days) < min(fold.test_days)
        # 학습 끝과 시험 시작 사이에 embargo 1거래일이 비어 있다
        assert DAYS.index(min(fold.test_days)) - DAYS.index(max(fold.train_days)) == 2
        assert not held & set(fold.train_days) and not held & set(fold.test_days)
        covered += fold.test_days
    assert len(covered) == len(set(covered))                 # 시험 구간끼리 겹치지 않는다
    assert len(folds[0].train_days) == 60
    assert walk_forward(DAYS[:50], p) == []                   # 학습 일수가 모자라면 분할 없음


def synthetic_candidates(seed: int = 0) -> pd.DataFrame:
    """f1 이 클수록 이길 확률이 높은 가짜 후보 (날마다 50행)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in DAYS:
        f1 = rng.normal(0, 1, 50)
        f2 = rng.normal(0, 1, 50)
        net = 0.004 * f1 + rng.normal(0, 0.006, 50) - 0.002
        rows.append(pd.DataFrame({"date": day, "f1": f1, "f2": f2, "net_ret": net, "label": (net > 0.001).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def model_params():
    settings = load_train_settings()
    return dataclasses.replace(settings.model, params={**settings.model.params, "max_iter": 50,
                                                       "min_samples_leaf": 20})


def test_model_learns_signal_and_clips_with_train_only(tmp_path: Path) -> None:
    frame = synthetic_candidates()
    train = frame[frame["date"] < DAYS[100]]
    model = fit_model(train, ["f1", "f2"], model_params())
    # 자르기 경계는 학습 구간 분위수
    assert np.allclose(model.low, np.nanquantile(train[["f1", "f2"]].to_numpy(), 0.01, axis=0))
    test = frame[frame["date"] >= DAYS[100]].copy()
    predicted = test.join(model.predict(test))
    assert auc(predicted) > 0.7
    assert np.corrcoef(predicted["exp_ret"], predicted["net_ret"])[0, 1] > 0.4
    model.save(tmp_path / "m.joblib")
    np.testing.assert_allclose(EntryModel.load(tmp_path / "m.joblib").predict(test)["win_prob"],
                               predicted["win_prob"])


def test_walk_forward_predictions_ignore_future() -> None:
    """분할 k 의 예측은 그 시험 구간 뒤 데이터를 바꿔도 그대로다."""
    frame = synthetic_candidates()
    folds = walk_forward(DAYS, params(min_train_days=60, test_days=20, embargo_days=1, holdout_days=20))
    base = walk_forward_predict(frame, ["f1", "f2"], folds, model_params())
    first_test_end = max(folds[0].test_days)
    changed = frame.copy()
    later = changed["date"] > first_test_end
    changed.loc[later, ["f1", "net_ret"]] = 99.0
    changed.loc[later, "label"] = 1
    after = walk_forward_predict(changed, ["f1", "f2"], folds, model_params())
    first = base["fold"] == 0
    np.testing.assert_allclose(base.loc[first, "win_prob"], after.loc[after["fold"] == 0, "win_prob"])
    assert set(base["fold"]) == {fold.index for fold in folds}
    # 최종 시험 구간 행은 어느 분할의 예측에도 없다
    assert base["date"].max() < DAYS[-20]
