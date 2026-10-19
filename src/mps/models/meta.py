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
    """학습 데이터 분위수로 피처 값을 자른다. NaN 은 그대로 둔다 (HGB 가 결측을 처리한다)."""

    q_low: float
    q_high: float
    low_: np.ndarray | None = None
    high_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> FeatureClipper:
        self.low_ = np.nanquantile(X, self.q_low, axis=0)
        self.high_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.low_ is None or self.high_ is None:
            raise RuntimeError("fit 전에 transform 을 부를 수 없습니다")
        lo = np.where(np.isnan(self.low_), -np.inf, self.low_)
        hi = np.where(np.isnan(self.high_), np.inf, self.high_)
        return np.clip(X, lo, hi)


@dataclass
class MetaModel:
    """메타 판단 모델 (클리퍼 + 분류기 + 조건부 평균 수익률)."""

    spec: ModelSpec
    columns: list[str]
    clipper: FeatureClipper | None = None
    clf: Classifier | None = None
    win_mean_: float = 0.0
    loss_mean_: float = 0.0
    base_rate_: float = 0.0
    info: dict[str, object] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> MetaModel:
        """학습. train 에는 columns, label, net_ret 컬럼이 있어야 한다. 모든 통계는 train 에서만 구한다."""
        X = train[self.columns].to_numpy(dtype=float)
        y = train["label"].to_numpy(dtype=int)
        r = train["net_ret"].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            raise ValueError("학습 데이터에 승·패가 모두 있어야 합니다")
        self.clipper = FeatureClipper(*self.spec.clip_quantiles).fit(X)
        self.clf = make_classifier(self.spec).fit(self.clipper.transform(X), y)
        self.win_mean_ = float(r[y == 1].mean())
        self.loss_mean_ = float(r[y == 0].mean())
        self.base_rate_ = float(y.mean())
        self.info = {"n_train": int(len(y)), "base_rate": self.base_rate_,
                     "win_mean": self.win_mean_, "loss_mean": self.loss_mean_}
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """p_win(승리 확률)과 exp_ret(비용 차감 후 기대수익률, 소수)을 반환한다. 행 순서는 df 와 같다."""
        if self.clf is None or self.clipper is None:
            raise RuntimeError("학습되지 않은 모델입니다")
        X = self.clipper.transform(df[self.columns].to_numpy(dtype=float))
        p = self.clf.predict_proba(X)[:, 1]
        exp = p * self.win_mean_ + (1 - p) * self.loss_mean_
        return pd.DataFrame({"p_win": p, "exp_ret": exp}, index=df.index)

    # ----- 저장 -----

    def save(self, folder: Path, extra: dict[str, object] | None = None) -> None:
        """folder/model.pkl, folder/meta.json 으로 저장한다. 이미 있으면 덮어쓰지 않는다."""
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "model.pkl").open("xb") as f:
            pickle.dump(self, f)
        meta = {"columns": self.columns, "spec": self.spec.__dict__, **self.info, **(extra or {})}
        with (folder / "meta.json").open("x", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1, default=str)

    @staticmethod
    def load(folder: Path) -> MetaModel:
        """저장된 모델을 읽는다 (직접 만든 파일만 읽는다. pickle 은 신뢰된 파일에만 쓴다)."""
        with (folder / "model.pkl").open("rb") as f:
            model = pickle.load(f)
        if not isinstance(model, MetaModel):
            raise TypeError("MetaModel 파일이 아닙니다")
        return model
