"""학습 모듈 설정 로더: config/strategy.yaml (전략), config/train.yaml (학습·검증·백테스트).

- 전략 설정(피처·신호·진입·청산)은 나중에 거래 모듈도 같은 파일을 읽는다. 학습과 매매가 같은 규칙을 쓰게 하려는 것이다
- DB 는 읽거나 쓰지 않는다
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mps.common.config import ConfigError, parse_hhmm, read_config


@dataclass(frozen=True)
class FeatureParams:
    return_windows: tuple[int, ...]
    vol_window: int
    rel_volume_window: int
    opening_range_minutes: int
    daily_atr_window: int
    daily_ma_window: int
    context_symbol: str


@dataclass(frozen=True)
class SignalParams:
    orb_min_break_atr: float
    vwap_trend_window: int
    vwap_max_dist_atr: float


@dataclass(frozen=True)
class EntryParams:
    start: dt.time
    end: dt.time
    min_win_return: float
    min_expected_return: float


@dataclass(frozen=True)
class ExitParams:
    """청산 규칙 ①~⑤. *_atr 은 일 ATR 배수, *_pct 는 고점 대비 비율."""

    hard_stop_atr: float
    trail_atr: float
    trail_min_pct: float
    trail_max_pct: float
    breakeven_trigger_atr: float
    tighten_trigger_atr: float
    tighten_trail_atr: float
    force_close: dt.time


@dataclass(frozen=True)
class Strategy:
    features: FeatureParams
    signals: SignalParams
    entry: EntryParams
    exits: ExitParams


@dataclass(frozen=True)
class DataParams:
    calendar_symbol: str
    include_preferred: bool


@dataclass(frozen=True)
class CandidateParams:
    stride_minutes: int
    signal_cooldown_minutes: int


@dataclass(frozen=True)
class WalkForwardParams:
    min_train_days: int
    test_days: int
    embargo_days: int
    holdout_days: int


@dataclass(frozen=True)
class ModelParams:
    params: dict[str, Any]
    random_state: int
    clip_quantiles: tuple[float, float]


@dataclass(frozen=True)
class BacktestParams:
    trading_capital: int
    risk_per_trade_rate: float
    max_trades_per_day: int
    max_concurrent_positions: int
    daily_loss_limit_rate: float
    max_consecutive_losses: int


@dataclass(frozen=True)
class TrainSettings:
    data: DataParams
    candidates: CandidateParams
    walk_forward: WalkForwardParams
    model: ModelParams
    backtest: BacktestParams


def load_strategy(config_dir: Path | None = None) -> Strategy:
    """strategy.yaml 을 읽어 검증한다. 예외: 항목이 없거나 범위가 틀리면 ConfigError."""
    data = read_config("strategy.yaml", config_dir)
    try:
        f, s, e, x = data["features"], data["signals"], data["entry"], data["exits"]
        strategy = Strategy(
            features=FeatureParams(
                return_windows=tuple(int(w) for w in f["return_windows"]),
                vol_window=int(f["vol_window"]),
                rel_volume_window=int(f["rel_volume_window"]),
                opening_range_minutes=int(f["opening_range_minutes"]),
                daily_atr_window=int(f["daily_atr_window"]),
                daily_ma_window=int(f["daily_ma_window"]),
                context_symbol=str(f["context_symbol"]),
            ),
            signals=SignalParams(
                orb_min_break_atr=float(s["orb"]["min_break_atr"]),
                vwap_trend_window=int(s["vwap_pullback"]["trend_window"]),
                vwap_max_dist_atr=float(s["vwap_pullback"]["max_dist_atr"]),
            ),
            entry=EntryParams(
                start=parse_hhmm(e["start"], "entry.start"),
                end=parse_hhmm(e["end"], "entry.end"),
                min_win_return=float(e["min_win_return"]),
                min_expected_return=float(e["min_expected_return"]),
            ),
            exits=ExitParams(
                hard_stop_atr=float(x["hard_stop_atr"]),
                trail_atr=float(x["trail_atr"]),
                trail_min_pct=float(x["trail_min_pct"]),
                trail_max_pct=float(x["trail_max_pct"]),
                breakeven_trigger_atr=float(x["breakeven_trigger_atr"]),
                tighten_trigger_atr=float(x["tighten_trigger_atr"]),
                tighten_trail_atr=float(x["tighten_trail_atr"]),
                force_close=parse_hhmm(x["force_close"], "exits.force_close"),
            ),
        )
    except (KeyError, TypeError, ValueError) as err:
        raise ConfigError(f"strategy.yaml 형식 오류: {err}") from err
    x = strategy.exits
    if min(x.hard_stop_atr, x.trail_atr, x.tighten_trail_atr) <= 0:
        raise ConfigError("strategy.yaml exits 의 손절·추적 배수는 양수여야 합니다")
    # 조임 배수가 더 크면 고점이 오를 때 손절가가 내려갈 수 있다 (손절가는 올리기만 한다)
    if x.tighten_trail_atr > x.trail_atr:
        raise ConfigError("strategy.yaml exits.tighten_trail_atr 는 trail_atr 이하여야 합니다")
    if not 0 < x.trail_min_pct <= x.trail_max_pct < 1:
        raise ConfigError("strategy.yaml exits 는 0 < trail_min_pct ≤ trail_max_pct < 1 이어야 합니다")
    if not strategy.entry.start < strategy.entry.end < x.force_close:
        raise ConfigError("strategy.yaml 은 entry.start < entry.end < exits.force_close 이어야 합니다")
    if min(strategy.features.return_windows) <= 0:
        raise ConfigError("strategy.yaml features.return_windows 는 양수여야 합니다")
    return strategy


def load_train_settings(config_dir: Path | None = None) -> TrainSettings:
    """train.yaml 을 읽어 검증한다. 예외: 항목이 없거나 범위가 틀리면 ConfigError."""
    data = read_config("train.yaml", config_dir)
    try:
        d, c, w, m, b = data["data"], data["candidates"], data["walk_forward"], data["model"], data["backtest"]
        settings = TrainSettings(
            data=DataParams(str(d["calendar_symbol"]), bool(d["include_preferred"])),
            candidates=CandidateParams(int(c["stride_minutes"]), int(c["signal_cooldown_minutes"])),
            walk_forward=WalkForwardParams(int(w["min_train_days"]), int(w["test_days"]), int(w["embargo_days"]),
                                           int(w["holdout_days"])),
            model=ModelParams(dict(m["params"]), int(m["random_state"]),
                              (float(m["clip_quantiles"][0]), float(m["clip_quantiles"][1]))),
            backtest=BacktestParams(int(b["trading_capital"]), float(b["risk_per_trade_rate"]),
                                    int(b["max_trades_per_day"]), int(b["max_concurrent_positions"]),
                                    float(b["daily_loss_limit_rate"]), int(b["max_consecutive_losses"])),
        )
    except (KeyError, TypeError, ValueError, IndexError) as err:
        raise ConfigError(f"train.yaml 형식 오류: {err}") from err
    if settings.candidates.stride_minutes <= 0 or settings.walk_forward.test_days <= 0:
        raise ConfigError("train.yaml stride_minutes, test_days 는 양수여야 합니다")
    low, high = settings.model.clip_quantiles
    if not 0 <= low < high <= 1:
        raise ConfigError("train.yaml model.clip_quantiles 는 0 ≤ 하한 < 상한 ≤ 1 이어야 합니다")
    return settings
