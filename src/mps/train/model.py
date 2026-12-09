"""진입 판단 모델: HistGradientBoosting 분류(승 확률) + 회귀(비용 차감 순수익률 기대값).

- 입력 피처는 candidates.mode_features 가 정한다. 라벨 열(net_ret, label)은 정답으로만 쓴다
- 피처 자르기(clip) 분위수는 학습 구간에서만 구해 시험 구간에 그대로 쓴다 (시험 구간 분포를 미리 보지 않는다)
- 진입 판단: 기대 순수익률 > strategy.entry.min_expected_return
- 모델 파일 저장·읽기는 joblib (학습 폴더 models/). DB 에는 실행 기록만 남긴다 (scripts/train.py)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from mps.train.settings import ModelParams
from mps.train.split import Fold


@dataclass
class EntryModel:
    """학습된 분류·회귀 모델과 피처 자르기 경계."""

    features: list[str]
    low: np.ndarray
    high: np.ndarray
    classifier: HistGradientBoostingClassifier
    regressor: HistGradientBoostingRegressor

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """출력: win_prob (승 확률), exp_ret (기대 순수익률). 입력 행 순서 그대로."""
        x = self._matrix(frame)
        return pd.DataFrame({"win_prob": self.classifier.predict_proba(x)[:, 1],
                             "exp_ret": self.regressor.predict(x)}, index=frame.index)

    def _matrix(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.features].to_numpy(np.float64)
        # NaN 은 그대로 둔다 (HGB 가 결측을 따로 다룬다). 자르기는 학습 구간 경계로만
        return np.where(np.isnan(x), np.nan, np.clip(x, self.low, self.high))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> EntryModel:
        return joblib.load(path)


def fit_model(train: pd.DataFrame, features: list[str], params: ModelParams) -> EntryModel:
    """학습 구간 행으로 모델을 만든다. 예외: 행이 없거나 승패가 한쪽뿐이면 ValueError."""
    if train.empty or train["label"].nunique() < 2:
        raise ValueError("학습 행이 없거나 승·패 중 한쪽뿐입니다")
    x = train[features].to_numpy(np.float64)
    low_q, high_q = params.clip_quantiles
    low = np.nanquantile(x, low_q, axis=0)
    high = np.nanquantile(x, high_q, axis=0)
    # 학습 구간에서 값이 전부 NaN 인 피처는 자르지 않는다
    low = np.where(np.isnan(low), -np.inf, low)
    high = np.where(np.isnan(high), np.inf, high)
    clipped = np.where(np.isnan(x), np.nan, np.clip(x, low, high))
    classifier = HistGradientBoostingClassifier(random_state=params.random_state, **params.params)
    regressor = HistGradientBoostingRegressor(random_state=params.random_state, **params.params)
    classifier.fit(clipped, train["label"].to_numpy())
    regressor.fit(clipped, train["net_ret"].to_numpy(np.float64))
    return EntryModel(list(features), low, high, classifier, regressor)


def walk_forward_predict(candidates: pd.DataFrame, features: list[str], folds: list[Fold],
                         params: ModelParams) -> pd.DataFrame:
    """분할마다 학습 구간으로 모델을 만들어 시험 구간 후보를 예측한다.

    출력: 시험 구간 후보 행 + fold, win_prob, exp_ret (분할 순서). 학습이 불가능한 분할은 건너뛴다
    """
    outputs: list[pd.DataFrame] = []
    for fold in folds:
        train = candidates[candidates["date"].isin(set(fold.train_days))]
        test = candidates[candidates["date"].isin(set(fold.test_days))]
        if test.empty:
            continue
        try:
            model = fit_model(train, features, params)
        except ValueError:
            continue
        predicted = test.join(model.predict(test))
        predicted.insert(0, "fold", fold.index)
        outputs.append(predicted)
    if not outputs:
        return candidates.iloc[0:0].assign(fold=pd.Series(dtype=int), win_prob=pd.Series(dtype=float),
                                           exp_ret=pd.Series(dtype=float))
    return pd.concat(outputs).reset_index(drop=True)


def auc(predictions: pd.DataFrame) -> float:
    """시험 구간 승 확률의 AUC (승·패가 둘 다 있을 때만, 아니면 NaN)."""
    if predictions.empty or predictions["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(predictions["label"], predictions["win_prob"]))
