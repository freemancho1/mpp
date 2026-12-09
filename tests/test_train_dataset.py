"""train/dataset.py 와 train/candidates.py: 달 캐시 만들기·건너뛰기·다시 만들기, 표본 종목, 방식별 후보."""

from __future__ import annotations

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mps.common.config import load_market
from mps.common.costs import load_costs
from mps.common.timeutil import kst
from mps.train.candidates import mode_features, select_candidates
from mps.train.data import session_slots
from mps.train.dataset import build_dataset, load_dataset, read_manifest
from mps.train.features import feature_columns
from mps.train.labels import LABEL_COLUMNS
from mps.train.settings import load_strategy, load_train_settings

MONTH_DAYS = [dt.date(2026, 3, 2), dt.date(2026, 3, 3), dt.date(2026, 3, 4)]
PREV_DAY = dt.date(2026, 2, 27)


def seed_store(store, symbols=("AAA", "BBB", "CCC", "069500"), members=("AAA", "BBB")) -> None:
    """2월 말 ~ 3월 초 분봉, 그 전 60거래일 일봉, 3월 학습 종목군."""
    rng = np.random.default_rng(3)
    slots = session_slots(load_market())
    daily_days = list(pd.bdate_range(end=MONTH_DAYS[-1], periods=60).date)
    for symbol in symbols:
        close = 10_000.0
        rows = []
        for day in daily_days:
            close *= float(np.exp(rng.normal(0, 0.02)))
            rows.append({"symbol": symbol, "date": day, "open": round(close), "high": round(close * 1.02),
                         "low": round(close * 0.98), "close": round(close), "volume": 1, "value": 1})
        store.daily_bars.upsert_frame(pd.DataFrame(rows), adjusted=True)
        for day in [PREV_DAY, *MONTH_DAYS]:
            path = 10_000 * np.exp(np.cumsum(rng.normal(0, 0.002, len(slots))))
            frame = pd.DataFrame({
                "symbol": symbol, "ts": [pd.Timestamp(kst(day, wall)) for wall in slots],
                "open": np.r_[10_000, path[:-1]].round().astype(int), "close": path.round().astype(int),
                "volume": rng.integers(1, 500, len(slots))})
            frame["high"] = frame[["open", "close"]].max(axis=1) + 10
            frame["low"] = frame[["open", "close"]].min(axis=1) - 10
            frame["acml_value"] = (frame["close"] * frame["volume"]).cumsum()
            store.minute_bars.upsert_frame(frame)
    store.universe.replace_month(MONTH_DAYS[0], pd.DataFrame({
        "symbol": list(members), "rank": range(1, len(members) + 1), "avg_value": 1, "last_close": 1}))


@pytest.fixture
def parts():
    settings = load_train_settings()
    # 테스트 저장소에는 거래일 기준 종목(005930)이 없어 AAA 일봉으로 거래일을 정한다
    settings = dataclasses.replace(settings, data=dataclasses.replace(settings.data, calendar_symbol="AAA"))
    return load_market(), load_strategy(), load_costs(), settings


def test_build_skip_and_rebuild(store, tmp_path: Path, parts) -> None:
    market, strategy, costs, settings = parts
    seed_store(store)
    results = build_dataset(store, tmp_path, market, strategy, costs, settings, MONTH_DAYS[0], MONTH_DAYS[-1])
    assert [(r.month, r.status) for r in results] == [("2026-03", "built")]
    frame = load_dataset(tmp_path)
    # 표본은 그 달 학습 종목군만 (맥락 종목·종목군 밖 종목은 행이 없다)
    assert set(frame["symbol"]) == {"AAA", "BBB"}
    assert set(frame["date"]) == set(MONTH_DAYS)
    for column in (*feature_columns(strategy, True), *LABEL_COLUMNS, "on_grid"):
        assert column in frame.columns
    assert frame["ctx_ret_5"].notna().any()
    # 같은 설정·같은 거래일이면 건너뛴다
    again = build_dataset(store, tmp_path, market, strategy, costs, settings, MONTH_DAYS[0], MONTH_DAYS[-1])
    assert again[0].status == "skipped"
    # 백필로 그 달 분봉이 늘면 다시 만든다
    store.minute_bars.upsert_frame(store.minute_bars.read_frame(["AAA"], MONTH_DAYS[0], MONTH_DAYS[0])
                                   .assign(symbol="EEE"))
    assert build_dataset(store, tmp_path, market, strategy, costs, settings, MONTH_DAYS[0],
                         MONTH_DAYS[-1])[0].status == "built"
    # 전략 설정이 바뀌면 다시 만든다
    changed = dataclasses.replace(strategy, entry=dataclasses.replace(strategy.entry, min_win_return=0.002))
    rebuilt = build_dataset(store, tmp_path, market, changed, costs, settings, MONTH_DAYS[0], MONTH_DAYS[-1])
    assert rebuilt[0].status == "built"
    assert read_manifest(tmp_path)["2026-03"]["last_day"] == "2026-03-04"


def test_month_without_universe_is_empty(store, tmp_path: Path, parts) -> None:
    market, strategy, costs, settings = parts
    seed_store(store)
    results = build_dataset(store, tmp_path, market, strategy, costs, settings, PREV_DAY, PREV_DAY)
    assert [(r.month, r.status) for r in results] == [("2026-02", "empty")]


def test_candidate_modes(store, tmp_path: Path, parts) -> None:
    market, strategy, costs, settings = parts
    seed_store(store)
    build_dataset(store, tmp_path, market, strategy, costs, settings, MONTH_DAYS[0], MONTH_DAYS[-1])
    frame = load_dataset(tmp_path)
    b = select_candidates(frame, "B", settings.candidates)
    c = select_candidates(frame, "C", settings.candidates)
    a = select_candidates(frame, "A", settings.candidates)
    assert len(b) == len(c) and b["on_grid"].all()
    assert ((b["slot"] - 15) % settings.candidates.stride_minutes == 0).all()
    assert ((a["sig_orb"] > 0) | (a["sig_vwap"] > 0)).all() and len(a) > 0
    # 같은 종목·날·같은 규칙 신호는 cooldown 분 안에 두 번 고르지 않는다 (규칙마다 따로 센 뒤 합집합)
    expected: set[tuple] = set()
    for column in ("sig_orb", "sig_vwap"):
        for (symbol, day), group in frame[frame[column] > 0].groupby(["symbol", "date"]):
            last = None
            for slot in sorted(group["slot"]):
                if last is None or slot - last >= settings.candidates.signal_cooldown_minutes:
                    expected.add((symbol, day, slot))
                    last = slot
    assert set(zip(a["symbol"], a["date"], a["slot"])) == expected
    assert "sig_orb" in mode_features("A", strategy) and "sig_orb" not in mode_features("B", strategy)
    assert "sig_orb" in mode_features("C", strategy)
    with pytest.raises(ValueError):
        select_candidates(frame, "D", settings.candidates)
