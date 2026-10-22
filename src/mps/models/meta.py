"""메타 판단 모델: 셋업이 비용 차감 후 이길 확률과 기대수익률을 추정한다.

구성
- FeatureClipper: 학습 구간 분위수로 피처를 자른다 (파라미터는 fit 에 들어온 학습 데이터에서만 구한다)
- HGB 분류기: P(label=1 | 피처)
- 기대수익률: E[r] = p × (학습 구간 승리 평균 수익률) + (1−p) × (학습 구간 패배 평균 수익률)

모델 종류는 MetaModel 뒤에 숨겨서 나중에 LightGBM 등으로 바꿀 수 있게 한다.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from mps.common.config import ModelSpec


class Classifier(Protocol):
    """분류기 인터페이스 (sklearn 호환)."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> Classifier: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


def make_classifier(spec: ModelSpec) -> Classifier:
    """설정으로 분류기를 만든다."""
    if spec.type == "hgb":
        return HistGradientBoostingClassifier(random_state=spec.random_state, **spec.params)
    raise ValueError(f"지원하지 않는 모델 종류입니다: {spec.type}")


@dataclass
class FeatureClipper:
    """학습 데이터 분위수로 피처 값을 자른다. NaN 은 그대로 둔다 (HGB 가 결측을 처리한다).

    극단값(예: ATR 이 거의 0 이라 나눗셈이 터진 값)이 트리 분할을 끌고 가지 않게 하려는 것이다.
    분위수는 반드시 학습 구간에서만 구한다 (검증 구간 값이 들어가면 누출).
    """

    q_low: float                    # 하위 분위수 (예: 0.01)
    q_high: float                   # 상위 분위수 (예: 0.99)
    low_: np.ndarray | None = None  # 피처별 하한 (fit 후)
    high_: np.ndarray | None = None  # 피처별 상한 (fit 후)

    def fit(self, X: np.ndarray) -> FeatureClipper:
        """X(행 = 표본, 열 = 피처)의 열별 분위수를 구한다. NaN 은 빼고 계산한다."""
        self.low_ = np.nanquantile(X, self.q_low, axis=0)
        self.high_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """열별 [하한, 상한] 으로 자른다. 학습 때 값이 하나도 없던 열은 자르지 않는다."""
        if self.low_ is None or self.high_ is None:
            raise RuntimeError("fit 전에 transform 을 부를 수 없습니다")
        lower = np.where(np.isnan(self.low_), -np.inf, self.low_)
        upper = np.where(np.isnan(self.high_), np.inf, self.high_)
        return np.clip(X, lower, upper)


@dataclass
class MetaModel:
    """메타 판단 모델 (클리퍼 + 분류기 + 조건부 평균 수익률).

    - 분류기: P(label=1 | 피처) = 승리 확률 p_win
    - 기대수익률: exp_ret = p_win × (학습 구간 승리 평균 수익률) + (1 − p_win) × (학습 구간 패배 평균 수익률)
    """

    spec: ModelSpec
    columns: list[str]                     # 입력 피처 이름 (순서 고정)
    clipper: FeatureClipper | None = None
    classifier: Classifier | None = None
    win_mean_: float = 0.0                 # 학습 구간 승리 표본의 평균 비용 후 수익률
    loss_mean_: float = 0.0                # 학습 구간 패배 표본의 평균 비용 후 수익률
    base_rate_: float = 0.0                # 학습 구간 승률
    info: dict[str, object] = field(default_factory=dict)

    def __setstate__(self, state: dict[str, object]) -> None:
        """예전 이름(clf)으로 저장된 모델 파일도 읽을 수 있게 한다 (2026-10-22 이름 정리 전 파일)."""
        if "clf" in state:
            state["classifier"] = state.pop("clf")
        self.__dict__.update(state)

    def fit(self, train: pd.DataFrame) -> MetaModel:
        """학습. train 에는 columns, label, net_ret 컬럼이 있어야 한다. 모든 통계는 train 에서만 구한다."""
        # X: 표본 × 피처 행렬, y: 승패(0/1), net_returns: 비용 후 수익률 (sklearn 관례대로 X, y)
        X = train[self.columns].to_numpy(dtype=float)
        y = train["label"].to_numpy(dtype=int)
        net_returns = train["net_ret"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            raise ValueError("학습 데이터에 승·패가 모두 있어야 합니다")
        # 1) 극단값 자르기 기준을 학습 데이터로 정하고 → 2) 잘라낸 값으로 분류기를 학습한다
        self.clipper = FeatureClipper(*self.spec.clip_quantiles).fit(X)
        self.classifier = make_classifier(self.spec).fit(self.clipper.transform(X), y)
        # 기대수익률 계산에 쓸 승리·패배 평균 수익률 (학습 구간에서만)
        self.win_mean_ = float(net_returns[y == 1].mean())
        self.loss_mean_ = float(net_returns[y == 0].mean())
        self.base_rate_ = float(y.mean())
        self.info = {"n_train": int(len(y)), "base_rate": self.base_rate_,
                     "win_mean": self.win_mean_, "loss_mean": self.loss_mean_}
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """p_win(승리 확률)과 exp_ret(비용 차감 후 기대수익률, 소수)을 반환한다. 행 순서는 df 와 같다."""
        if self.classifier is None or self.clipper is None:
            raise RuntimeError("학습되지 않은 모델입니다")
        # 학습 때 정한 기준으로 자른 뒤 예측한다 (예측 데이터로 기준을 다시 구하지 않는다)
        X = self.clipper.transform(df[self.columns].to_numpy(dtype=float))
        p_win = self.classifier.predict_proba(X)[:, 1]
        expected_return = p_win * self.win_mean_ + (1 - p_win) * self.loss_mean_
        return pd.DataFrame({"p_win": p_win, "exp_ret": expected_return}, index=df.index)

    # ----- 저장 -----

    def save(self, folder: Path, extra: dict[str, object] | None = None) -> None:
        """folder/model.pkl, folder/meta.json 으로 저장한다. 이미 있으면 덮어쓰지 않는다."""
        folder.mkdir(parents=True, exist_ok=True)
        # "xb"/"x": 이미 있으면 실패 (학습 결과를 덮어쓰지 않는다)
        with (folder / "model.pkl").open("xb") as file:
            pickle.dump(self, file)
        meta = {"columns": self.columns, "spec": self.spec.__dict__, **self.info, **(extra or {})}
        with (folder / "meta.json").open("x", encoding="utf-8") as file:
            json.dump(meta, file, ensure_ascii=False, indent=1, default=str)

    @staticmethod
    def load(folder: Path) -> MetaModel:
        """저장된 모델을 읽는다 (직접 만든 파일만 읽는다. pickle 은 신뢰된 파일에만 쓴다)."""
        with (folder / "model.pkl").open("rb") as file:
            model = pickle.load(file)
        if not isinstance(model, MetaModel):
            raise TypeError("MetaModel 파일이 아닙니다")
        return model
