"""피처·셋업·라벨을 묶어 메타 모델 학습용 이벤트 데이터셋을 만든다."""

from __future__ import annotations

import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, Paths, Strategy
from mps.features.bars import build_bar_dataset
from mps.features.features import compute_features, feature_columns
from mps.features.labels import label_events
from mps.models.setups import SETUP_NAMES, detect_setups


def n_bars_per_day(calendar: TradingCalendar) -> int:
    """하루 접속매매 분봉 수 (예: 09:00~15:20 → 380)."""
    market = calendar.market
    return (market.closing_auction_start.hour * 60 + market.closing_auction_start.minute
            - market.session_open.hour * 60 - market.session_open.minute)


def model_columns(strategy: Strategy) -> list[str]:
    """메타 모델 입력 컬럼 = 피처 + 셋업 종류 원-핫."""
    return feature_columns(strategy.features) + [f"setup_{n}" for n in SETUP_NAMES]


def add_setup_onehot(df: pd.DataFrame) -> pd.DataFrame:
    """setup 컬럼을 setup_<이름> 0/1 컬럼으로 펼친다."""
    out = df.copy()
    for name in SETUP_NAMES:
        out[f"setup_{name}"] = (out["setup"] == name).astype(float)
    return out


def build_features(paths: Paths, symbols: list[str], calendar: TradingCalendar, strategy: Strategy) -> pd.DataFrame:
    """raw → 분봉(bars/ 저장) → 피처. 여러 종목은 종목·날짜·bar_idx 순으로 이어 붙인다."""
    frames = []
    # 종목마다 따로 분봉·피처를 만든다 (장중 창이 종목 사이에 섞이지 않게)
    for symbol in symbols:
        bars, daily = build_bar_dataset(paths["raw_ticks"], paths["raw_orderbook"], paths["bars"], symbol, calendar)
        frames.append(compute_features(bars, daily, strategy.features, n_bars_per_day(calendar)))
    return pd.concat(frames, ignore_index=True)


def build_event_dataset(features: pd.DataFrame, strategy: Strategy, costs: Costs,
                        calendar: TradingCalendar) -> pd.DataFrame:
    """이벤트별로 결정 시점 피처와 라벨을 붙인 데이터셋.

    출력: 이벤트 컬럼 + 라벨 컬럼 + model_columns(strategy). 결정 시각(end_ts) 오름차순
          attrs["n_censored"] = 데이터 끝까지 완료되지 않아 뺀 이벤트 수
    피처는 이벤트 분봉(row) 행에서만 가져온다 (라벨 구간 데이터는 피처에 들어가지 않는다)
    """
    # 1) 셋업(진입 후보) 이벤트 → 2) 라벨 (미래 분봉을 보는 것은 라벨뿐)
    events = detect_setups(features, strategy.setups)
    labels = label_events(features, events, strategy.exits, costs, calendar, strategy.entry.min_win_return)
    # 3) 결정 분봉(row)의 피처만 붙인다
    decision_features = (features.iloc[labels["row"].to_numpy()][feature_columns(strategy.features)]
                         .reset_index(drop=True))
    dataset = pd.concat([labels.reset_index(drop=True), decision_features], axis=1)
    # 4) 셋업 종류도 입력으로 (원-핫)
    dataset = add_setup_onehot(dataset)
    # 결정 시각 순 → 워크포워드가 시간 순으로 자를 수 있게
    dataset = dataset.sort_values(["end_ts", "setup"], kind="stable").reset_index(drop=True)
    dataset.attrs["n_censored"] = int(labels.attrs.get("n_censored", 0))
    return dataset
