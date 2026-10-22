"""워크포워드 분할·purge/embargo·메타 모델 테스트."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mps.common.calendar import TradingCalendar
from mps.common.config import ConfigError, load_model_config
from mps.common.timeutil import kst, to_epoch_ns
from mps.models.meta import FeatureClipper, MetaModel
from mps.models.validation import walk_forward_folds

CAL = TradingCalendar.from_config()
SPEC, WF = load_model_config()
DAYS = [pd.Timestamp(d) for d in CAL.trading_days(dt.date(2026, 1, 2), dt.date(2026, 9, 30))]


def _events(per_day: int = 5, hold_days: int = 0) -> pd.DataFrame:
    rows = []
    for d in DAYS:
        for k in range(per_day):
            t = kst(d.date(), dt.time(10, k))
            end = to_epoch_ns(t)
            t_end_day = CAL.trading_days(d.date(), d.date() + dt.timedelta(days=10))[min(hold_days, 5)]
            rows.append({"day": d, "end_ts": end, "t_end": to_epoch_ns(kst(t_end_day, dt.time(11, 0)))})
    return pd.DataFrame(rows)


def test_folds_are_time_ordered_and_disjoint() -> None:
    ev = _events()
    wf = dataclasses.replace(WF, train_days=60, test_days=20, step_days=20, embargo_days=2, min_train_events=10)
    folds = walk_forward_folds(ev, DAYS, wf)
    assert len(folds) >= 3
    for f in folds:
        assert not set(f.train_idx) & set(f.test_idx)
        tr_last = ev.loc[f.train_idx, "day"].max()
        te_first = ev.loc[f.test_idx, "day"].min()
        gap = DAYS.index(te_first) - DAYS.index(tr_last) - 1
        assert gap >= wf.embargo_days
        assert ev.loc[f.train_idx, "t_end"].max() < ev.loc[f.test_idx, "end_ts"].min()
    tests = np.concatenate([f.test_idx for f in folds])
    assert len(tests) == len(set(tests))                       # 검증 구간이 겹치지 않는다


def test_expanding_vs_rolling_train_window() -> None:
    ev = _events()
    base = dataclasses.replace(WF, train_days=60, test_days=20, step_days=20, embargo_days=0, min_train_events=10)
    exp = walk_forward_folds(ev, DAYS, dataclasses.replace(base, expanding=True))
    rol = walk_forward_folds(ev, DAYS, dataclasses.replace(base, expanding=False))
    assert all(f.train_days[0] == DAYS[0] for f in exp)
    assert all(DAYS.index(f.train_days[1]) - DAYS.index(f.train_days[0]) + 1 == 60 for f in rol)


def test_purge_removes_labels_overlapping_test() -> None:
    # 라벨이 2거래일 뒤에 끝나면, embargo 0 일 때 학습 끝 2일치 이벤트는 검증 구간과 겹친다
    ev = _events(hold_days=2)
    wf = dataclasses.replace(WF, train_days=60, test_days=20, step_days=20, embargo_days=0, min_train_events=10)
    f = walk_forward_folds(ev, DAYS, wf)[0]
    test_start = ev.loc[f.test_idx, "end_ts"].min()
    assert (ev.loc[f.train_idx, "t_end"] < test_start).all()
    last_train_days = ev.loc[f.train_idx, "day"].unique()
    assert DAYS[59] not in last_train_days and DAYS[58] not in last_train_days and DAYS[57] in last_train_days


def test_min_train_events_skips_small_folds() -> None:
    ev = _events(per_day=1)
    wf = dataclasses.replace(WF, train_days=20, test_days=20, step_days=20, embargo_days=0, min_train_events=50)
    folds = walk_forward_folds(ev, DAYS, wf)
    assert all(len(f.train_idx) >= 50 for f in folds)


def test_model_config_validation(config_dir: Path) -> None:
    import yaml

    p = config_dir / "model.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["walk_forward"]["embargo_days"] = -1
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_model_config(config_dir)


# ----- 메타 모델 -----

def _dataset(n: int, seed: int, signal: float = 1.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    logit = signal * x1 - 0.8
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    r = np.where(y == 1, rng.normal(0.008, 0.002, n), rng.normal(-0.006, 0.002, n))
    return pd.DataFrame({"x1": x1, "x2": x2, "label": y, "net_ret": r})


def test_meta_model_learns_signal_and_expected_return() -> None:
    train, test = _dataset(3000, 0), _dataset(1000, 1)
    m = MetaModel(SPEC, ["x1", "x2"]).fit(train)
    p = m.predict(test)
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(test["label"], p["p_win"]) > 0.7
    assert m.win_mean_ == pytest.approx(train.loc[train.label == 1, "net_ret"].mean())
    lo, hi = p["exp_ret"].min(), p["exp_ret"].max()
    assert m.loss_mean_ <= lo <= hi <= m.win_mean_
    assert (np.diff(p.sort_values("p_win")["exp_ret"].to_numpy()) >= -1e-12).all()  # p 에 단조


def test_clipper_uses_train_statistics_only() -> None:
    train = _dataset(2000, 0)
    test = _dataset(500, 1)
    m1 = MetaModel(SPEC, ["x1", "x2"]).fit(train)
    test2 = test.copy()
    test2.loc[:, "x1"] = test2["x1"] * 100          # 검증 데이터를 크게 바꿔도
    m1.predict(test2)
    lo = np.nanquantile(train[["x1", "x2"]].to_numpy(), SPEC.clip_quantiles[0], axis=0)
    assert np.allclose(m1.clipper.low_, lo)         # 학습 구간 통계 그대로
    X = m1.clipper.transform(test2[["x1", "x2"]].to_numpy())
    assert X[:, 0].max() <= m1.clipper.high_[0] + 1e-12


def test_clipper_keeps_nan_and_requires_fit() -> None:
    c = FeatureClipper(0.1, 0.9)
    with pytest.raises(RuntimeError):
        c.transform(np.zeros((2, 1)))
    c.fit(np.array([[1.0], [2.0], [np.nan], [3.0]]))
    assert np.isnan(c.transform(np.array([[np.nan]]))[0, 0])


def test_meta_requires_both_classes() -> None:
    d = _dataset(100, 0)
    d["label"] = 1
    with pytest.raises(ValueError):
        MetaModel(SPEC, ["x1"]).fit(d)


def test_model_save_load_and_no_overwrite(tmp_path: Path) -> None:
    train = _dataset(800, 0)
    m = MetaModel(SPEC, ["x1", "x2"]).fit(train)
    m.save(tmp_path / "m", extra={"version": "t"})
    back = MetaModel.load(tmp_path / "m")
    pd.testing.assert_frame_equal(m.predict(train), back.predict(train))
    assert json.loads((tmp_path / "m" / "meta.json").read_text(encoding="utf-8"))["columns"] == ["x1", "x2"]
    with pytest.raises(FileExistsError):
        m.save(tmp_path / "m")


def test_run_training_end_to_end(_isolate_data_root: Path, config_dir: Path) -> None:
    import yaml

    from mps.collect.synthetic import run_generation
    from mps.models.training import run_training

    # 45일 데이터 안에서 라벨이 완료되도록 청산 폭을 좁힌다 (넓으면 이긴 거래가 데이터 끝까지 이어져 빠진다)
    path = config_dir / "strategy.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["exits"].update(hard_stop_atr=0.5, trail_atr=0.5, trail_min_pct=0.002, tighten_trail_atr=0.3)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    run_generation("e2e", config_dir=config_dir, n_days=45)
    out = run_training("e2e", config_dir=config_dir, version="t1")
    base = _isolate_data_root.resolve() / "synthetic" / "e2e"
    assert out["n_events"] > 0 and out["n_censored"] >= 0 and out["median_holding_days"] >= 1
    assert (base / "models" / "t1" / "final" / "model.pkl").is_file()
    assert (base / "features" / "t1" / "events.parquet").is_file()
    assert not (_isolate_data_root.resolve() / "models").exists()   # 실제 데이터 폴더에는 쓰지 않는다


def test_oos_summary_joins_on_symbol_too() -> None:
    """두 종목이 같은 시각·같은 셋업 이벤트를 가질 때 예측과 라벨이 곱으로 붙지 않는지."""
    from mps.models.training import oos_summary

    events = pd.DataFrame({"symbol": ["A", "B"], "end_ts": [1, 1], "setup": ["orb", "orb"],
                           "label": [1, 0], "net_ret": [0.02, -0.01]})
    oos = pd.DataFrame({"symbol": ["A", "B"], "end_ts": [1, 1], "setup": ["orb", "orb"],
                        "p_win": [0.9, 0.1], "exp_ret": [0.01, -0.01]})
    summary = oos_summary(oos, events, min_exp_ret=0.0)
    assert summary["oos_auc"] == 1.0                 # 곱으로 붙으면 0.5 가 나온다
    assert summary["oos_n_approved"] == 1 and summary["oos_mean_ret_approved"] == 0.02
