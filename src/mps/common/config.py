"""config/ 폴더의 YAML 설정을 읽는 로더.

종목코드·비용·리스크 한도·실전/모의 전환·경로는 코드에 상수로 두지 않고
모두 이 모듈을 통해 config/ 에서 읽는다.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# 저장소 루트의 config/ 폴더 (src/mps/common/config.py 기준 상위 3단계)
DEFAULT_CONFIG_DIR: Path = Path(__file__).resolve().parents[3] / "config"

DATA_ROOT_ENV: str = "MPP_DATA_ROOT"

REAL: str = "real"
SYNTHETIC: str = "synthetic"

PAPER: str = "paper"
LIVE: str = "live"
_TRADING_MODES: frozenset[str] = frozenset({PAPER, LIVE})


class ConfigError(ValueError):
    """설정 파일 내용이 규칙에 맞지 않을 때 발생한다."""


@dataclass(frozen=True)
class Paths:
    """데이터 루트와 하위 폴더 경로.

    data_root: 데이터 루트 절대 경로
    dataset: 데이터셋 이름 ("real" | "synthetic")
    base: 데이터셋 기준 폴더 절대 경로 (real 은 data_root 와 같다)
    subdirs: 하위 폴더 이름 → 절대 경로 (base 기준)
    """

    data_root: Path
    subdirs: dict[str, Path]
    dataset: str = REAL
    base: Path | None = None

    def __getitem__(self, key: str) -> Path:
        return self.subdirs[key]


@dataclass(frozen=True)
class Symbol:
    """매매 대상 종목 한 건."""

    code: str
    name: str
    market: str
    enabled: bool


@dataclass(frozen=True)
class TickBand:
    """호가단위 구간. 가격이 below 미만이면 tick 적용 (below=None은 상한 없음). 단위: 원."""

    below: int | None
    tick: int


@dataclass(frozen=True)
class Costs:
    """비용 모델. 비율은 소수(0.002 = 0.20%), 슬리피지는 편도 틱 수."""

    sell_tax_rate: float
    commission_rate: float
    slippage_ticks: int
    price_limit_rate: float
    tick_size_table: tuple[TickBand, ...]
    max_participation_rate: float = 1.0


@dataclass(frozen=True)
class RiskLimits:
    """리스크 한도. 비율은 소수, force_close_time 은 KST "HH:MM" 또는 None(강제 청산 안 함)."""

    daily_loss_limit_rate: float
    max_trades_per_day: int
    max_consecutive_losses: int
    max_concurrent_positions: int
    max_weight_per_symbol: float
    max_weight_per_sector: float
    force_close_time: str | None
    kill_switch_file: str
    trading_capital: int
    risk_per_trade_rate: float
    confidence_full_size: float


@dataclass(frozen=True)
class Market:
    """시장 운영 정보. 시각은 KST 기준 벽시계 시각(시간대 정보는 calendar 에서 붙인다)."""

    session_open: dt.time
    closing_auction_start: dt.time
    session_close: dt.time
    holidays: frozenset[dt.date]


def parse_hhmm(value: str, name: str = "time") -> dt.time:
    """'HH:MM' 문자열을 time 으로 바꾼다. 형식이 틀리면 ConfigError."""
    hours, separator, minutes = str(value).partition(":")
    if not (separator and hours.isdigit() and minutes.isdigit() and 0 <= int(hours) < 24 and 0 <= int(minutes) < 60):
        raise ConfigError(f"{name} 은 'HH:MM' 형식이어야 합니다: {value}")
    return dt.time(int(hours), int(minutes))


def read_config(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """config_dir/name YAML 을 dict 로 읽는다. 다른 모듈의 설정 로더가 쓰는 공개 진입점."""
    return _read_yaml(name, config_dir)


def _read_yaml(name: str, config_dir: Path | None) -> dict[str, Any]:
    """config_dir/name 을 읽어 dict로 반환한다. 파일이 없거나 최상위가 dict가 아니면 ConfigError."""
    path = (config_dir or DEFAULT_CONFIG_DIR) / name
    if not path.is_file():
        raise ConfigError(f"설정 파일이 없습니다: {path}")
    with path.open(encoding="utf-8") as file:
        # safe_load: YAML 안의 임의 파이썬 객체 생성을 막는다
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"설정 파일 최상위는 매핑이어야 합니다: {path}")
    return data


def load_paths(config_dir: Path | None = None, dataset: str = REAL, variant: str | None = None) -> Paths:
    """데이터 루트와 하위 폴더 경로를 읽는다.

    입력: config_dir (None이면 저장소 config/), dataset ("real" 기본 | "synthetic"),
          variant (가상 데이터셋 안의 실행별 하위 폴더 이름. real 에는 쓸 수 없다)
    출력: Paths. 데이터 루트는 환경변수 MPP_DATA_ROOT → paths.yaml data_root 순으로 정한다.
    하위 폴더는 데이터셋 기준 폴더(paths.yaml datasets) 아래에 놓인다. 폴더를 만들지는 않는다.
    """
    data = _read_yaml("paths.yaml", config_dir)
    # 데이터 루트: 환경변수가 있으면 그것을 먼저 쓴다 (테스트·mppx 처럼 다른 루트를 쓸 때)
    root_str = os.environ.get(DATA_ROOT_ENV) or data.get("data_root")
    if not root_str:
        raise ConfigError("data_root 가 정해지지 않았습니다 (MPP_DATA_ROOT 또는 paths.yaml)")
    data_root = Path(root_str).expanduser().resolve()

    # 데이터셋 기준 폴더: real 은 루트 그대로, synthetic 은 루트/synthetic (실데이터와 섞이지 않게)
    datasets = data.get("datasets") or {REAL: ""}
    if dataset not in datasets:
        raise ConfigError(f"알 수 없는 데이터셋입니다: {dataset!r} (가능: {sorted(datasets)})")
    relative_dir = str(datasets[dataset] or "")
    if dataset != REAL and not relative_dir:
        raise ConfigError(f"{dataset} 데이터셋은 실제 데이터와 다른 폴더여야 합니다")
    # 루트 밖으로 나가는 경로(절대 경로, ..)는 막는다
    if Path(relative_dir).is_absolute() or ".." in Path(relative_dir).parts:
        raise ConfigError(f"데이터셋 경로는 데이터 루트 아래 상대 경로여야 합니다: {relative_dir!r}")
    base = data_root / relative_dir if relative_dir else data_root
    # variant: 가상 데이터 실행마다 따로 쓰는 하위 폴더 (예: synthetic/swing-s7)
    if variant is not None:
        if dataset == REAL:
            raise ConfigError("real 데이터셋에는 variant 를 쓸 수 없습니다")
        if not variant or "/" in variant or "\\" in variant or variant in (".", ".."):
            raise ConfigError(f"variant 이름이 잘못되었습니다: {variant!r}")
        base = base / variant

    # 하위 폴더 이름(raw_minute 등) → 절대 경로. 폴더를 만들지는 않는다
    subdirs = {key: base / sub for key, sub in (data.get("subdirs") or {}).items()}
    return Paths(data_root=data_root, subdirs=subdirs, dataset=dataset, base=base)


def load_symbols(config_dir: Path | None = None, enabled_only: bool = True) -> list[Symbol]:
    """종목 목록을 읽는다.

    입력: config_dir, enabled_only (True면 enabled 종목만)
    출력: Symbol 리스트 (파일에 적힌 순서)
    검증: 종목코드는 6자리 숫자 문자열, 중복 금지, 활성 종목 수 ≤ max_symbols (< 10)
    """
    data = _read_yaml("symbols.yaml", config_dir)
    max_symbols = int(data.get("max_symbols", 9))
    if not 1 <= max_symbols < 10:
        raise ConfigError(f"max_symbols 는 1 이상 10 미만이어야 합니다: {max_symbols}")

    symbols: list[Symbol] = []
    seen: set[str] = set()
    for item in data.get("symbols") or []:
        code = item.get("code")
        if not isinstance(code, str) or len(code) != 6 or not code.isdigit():
            raise ConfigError(f"종목코드는 6자리 숫자 문자열이어야 합니다 (따옴표 필요): {code!r}")
        if code in seen:
            raise ConfigError(f"종목코드가 중복되었습니다: {code}")
        seen.add(code)
        symbols.append(
            Symbol(
                code=code,
                name=str(item.get("name", "")),
                market=str(item.get("market", "")),
                enabled=bool(item.get("enabled", True)),
            )
        )

    enabled = [symbol for symbol in symbols if symbol.enabled]
    if len(enabled) > max_symbols:
        raise ConfigError(f"활성 종목 수 {len(enabled)} 가 max_symbols {max_symbols} 를 넘습니다")
    return enabled if enabled_only else symbols


def load_costs(config_dir: Path | None = None) -> Costs:
    """비용 모델을 읽는다.

    입력: config_dir
    출력: Costs (비율은 소수, 호가단위는 원)
    검증: 비율은 0 이상 1 미만, 호가단위 표는 below 오름차순이고 마지막 구간만 below=None
    """
    data = _read_yaml("costs.yaml", config_dir)
    try:
        costs = Costs(
            sell_tax_rate=float(data["sell_tax_rate"]),
            commission_rate=float(data["commission_rate"]),
            slippage_ticks=int(data["slippage_ticks"]),
            price_limit_rate=float(data["price_limit_rate"]),
            tick_size_table=tuple(
                TickBand(below=None if band["below"] is None else int(band["below"]), tick=int(band["tick"]))
                for band in data["tick_size_table"]
            ),
            max_participation_rate=float(data["max_participation_rate"]),
        )
    except KeyError as e:
        raise ConfigError(f"costs.yaml 에 필수 항목이 없습니다: {e}") from e

    for name in ("sell_tax_rate", "commission_rate", "price_limit_rate"):
        value = getattr(costs, name)
        if not 0 <= value < 1:
            raise ConfigError(f"{name} 는 0 이상 1 미만이어야 합니다: {value}")
    if not 0 < costs.max_participation_rate <= 1:
        raise ConfigError(f"max_participation_rate 는 0 초과 1 이하여야 합니다: {costs.max_participation_rate}")
    if costs.slippage_ticks < 0:
        raise ConfigError(f"slippage_ticks 는 0 이상이어야 합니다: {costs.slippage_ticks}")

    table = costs.tick_size_table
    if not table or table[-1].below is not None:
        raise ConfigError("tick_size_table 의 마지막 구간은 below: null 이어야 합니다")
    # 구간 상한은 중복 없이 오름차순이어야 tick_size 가 "처음 맞는 구간"을 바르게 찾는다
    bounds = [band.below for band in table[:-1]]
    if any(bound is None for bound in bounds) or bounds != sorted(set(bounds)):  # type: ignore[type-var]
        raise ConfigError("tick_size_table 의 below 는 중복 없이 오름차순이어야 합니다")
    if any(band.tick <= 0 for band in table):
        raise ConfigError("tick_size_table 의 tick 은 양수여야 합니다")
    return costs


def load_risk_limits(config_dir: Path | None = None) -> RiskLimits:
    """리스크 한도를 읽는다.

    입력: config_dir
    출력: RiskLimits (비율은 소수, 시각은 KST "HH:MM")
    검증: 필수 항목 존재, 한도 값은 양수, 비중은 (0, 1] 범위
    """
    data = _read_yaml("risk_limits.yaml", config_dir)
    try:
        limits = RiskLimits(
            daily_loss_limit_rate=float(data["daily_loss_limit_rate"]),
            max_trades_per_day=int(data["max_trades_per_day"]),
            max_consecutive_losses=int(data["max_consecutive_losses"]),
            max_concurrent_positions=int(data["max_concurrent_positions"]),
            max_weight_per_symbol=float(data["max_weight_per_symbol"]),
            max_weight_per_sector=float(data["max_weight_per_sector"]),
            force_close_time=None if data["force_close_time"] is None else str(data["force_close_time"]),
            kill_switch_file=str(data["kill_switch_file"]),
            trading_capital=int(data["trading_capital"]),
            risk_per_trade_rate=float(data["risk_per_trade_rate"]),
            confidence_full_size=float(data["confidence_full_size"]),
        )
    except KeyError as e:
        raise ConfigError(f"risk_limits.yaml 에 필수 항목이 없습니다: {e}") from e

    if not 0 < limits.daily_loss_limit_rate < 1:
        raise ConfigError(f"daily_loss_limit_rate 는 0 초과 1 미만이어야 합니다: {limits.daily_loss_limit_rate}")
    for name in ("max_trades_per_day", "max_consecutive_losses", "max_concurrent_positions"):
        if getattr(limits, name) < 1:
            raise ConfigError(f"{name} 는 1 이상이어야 합니다: {getattr(limits, name)}")
    for name in ("max_weight_per_symbol", "max_weight_per_sector"):
        if not 0 < getattr(limits, name) <= 1:
            raise ConfigError(f"{name} 는 0 초과 1 이하여야 합니다: {getattr(limits, name)}")
    if limits.force_close_time is not None:
        parse_hhmm(limits.force_close_time, "force_close_time")
    if limits.trading_capital <= 0:
        raise ConfigError(f"trading_capital 은 양수여야 합니다: {limits.trading_capital}")
    if not 0 < limits.risk_per_trade_rate < limits.daily_loss_limit_rate:
        raise ConfigError("risk_per_trade_rate 는 0 초과, daily_loss_limit_rate 미만이어야 합니다")
    if not 0 < limits.confidence_full_size <= 1:
        raise ConfigError(f"confidence_full_size 는 0 초과 1 이하여야 합니다: {limits.confidence_full_size}")
    if not limits.kill_switch_file:
        raise ConfigError("kill_switch_file 이 비어 있습니다")
    return limits


def load_trading_mode(config_dir: Path | None = None) -> str:
    """실전/모의 모드를 읽는다.

    입력: config_dir
    출력: "paper" 또는 "live". mode 항목이 없으면 "paper".
    알 수 없는 값이면 실전으로 해석하지 않고 ConfigError를 낸다.
    """
    data = _read_yaml("trading_mode.yaml", config_dir)
    # 항목이 없으면 모의. 실전은 사람이 이 파일에 live 라고 직접 써야만 켜진다 (CLAUDE.md 7절)
    mode = data.get("mode", PAPER)
    if not isinstance(mode, str) or mode.strip().lower() not in _TRADING_MODES:
        raise ConfigError(f"mode 는 'paper' 또는 'live' 여야 합니다: {mode!r}")
    return mode.strip().lower()


def is_live(config_dir: Path | None = None) -> bool:
    """실전 모드이면 True. 실전 전용 동작 앞에서는 반드시 이 함수로 명시적으로 확인한다."""
    return load_trading_mode(config_dir) == LIVE


def load_market(config_dir: Path | None = None) -> Market:
    """시장 운영 정보를 읽는다.

    입력: config_dir
    출력: Market (시각은 KST 벽시계 time, 휴장일은 date 집합)
    검증: 시작 < 동시호가 시작 ≤ 종료, 휴장일은 'YYYY-MM-DD'
    """
    data = _read_yaml("market.yaml", config_dir)
    try:
        session_open = parse_hhmm(data["session_open"], "session_open")
        auction_start = parse_hhmm(data["closing_auction_start"], "closing_auction_start")
        session_close = parse_hhmm(data["session_close"], "session_close")
    except KeyError as e:
        raise ConfigError(f"market.yaml 에 필수 항목이 없습니다: {e}") from e
    if not session_open < auction_start <= session_close:
        raise ConfigError("session_open < closing_auction_start <= session_close 이어야 합니다")
    holidays: set[dt.date] = set()
    for holiday in data.get("holidays") or []:
        try:
            # YAML 은 2026-01-01 을 date 로 바로 읽기도 하고 문자열로 두기도 해서 둘 다 받는다
            holidays.add(holiday if isinstance(holiday, dt.date) else dt.date.fromisoformat(str(holiday)))
        except ValueError as e:
            raise ConfigError(f"휴장일 형식이 잘못되었습니다: {holiday!r}") from e
    return Market(session_open, auction_start, session_close, frozenset(holidays))


@dataclass(frozen=True)
class FeatureParams:
    """피처 창 길이 (분봉 수, daily_* 는 거래일 수)."""

    atr_window: int
    opening_range_minutes: int
    return_windows: tuple[int, ...]
    flow_windows: tuple[int, ...]
    book_window: int
    vol_window: int
    rel_volume_window: int
    daily_atr_window: int
    daily_ma_window: int


@dataclass(frozen=True)
class SetupParams:
    """셋업 탐지 파라미터. 시각은 KST 벽시계 time."""

    entry_start: dt.time
    entry_end: dt.time
    cooldown_minutes: int
    orb: dict[str, Any]
    vwap_pullback: dict[str, Any]
    flow_surge: dict[str, Any]


@dataclass(frozen=True)
class ExitParams:
    """청산 규칙 = 거래 완료 기준 (mps.execution.exits). *_atr 은 일 ATR 배수, *_pct 는 고점 대비 비율(소수).

    시간 제한은 없다. 라벨도 같은 규칙으로 승패를 정한다. 0 인 트리거·목표는 사용하지 않는다.
    """

    hard_stop_atr: float
    trail_atr: float
    trail_min_pct: float
    trail_max_pct: float
    breakeven_trigger_atr: float
    tighten_trigger_atr: float
    tighten_trail_atr: float
    target_atr: float
    trend_exit: bool


@dataclass(frozen=True)
class EntryParams:
    """진입 승인 기준. 비율은 소수."""

    min_expected_return: float
    min_win_prob: float
    min_win_return: float  # 승리 기준 비용 후 수익률. 라벨 승패와 연속 손실 규칙(이하 이익은 중립)에 쓴다


@dataclass(frozen=True)
class Strategy:
    """config/strategy.yaml 전체."""

    features: FeatureParams
    setups: SetupParams
    exits: ExitParams
    entry: EntryParams


def load_strategy(config_dir: Path | None = None) -> Strategy:
    """전략 파라미터를 읽는다.

    검증: 창 길이는 양수, entry_start < entry_end, 청산 규칙 값 범위
    """
    data = _read_yaml("strategy.yaml", config_dir)
    try:
        # strategy.yaml 의 네 절: 피처 창, 셋업(진입 후보), 청산 규칙, 진입 승인 기준
        features_cfg, setups_cfg, exits_cfg, entry_cfg = (data["features"], data["setups"], data["exits"],
                                                          data["entry"])
        strategy = Strategy(
            features=FeatureParams(
                atr_window=int(features_cfg["atr_window"]),
                opening_range_minutes=int(features_cfg["opening_range_minutes"]),
                return_windows=tuple(int(window) for window in features_cfg["return_windows"]),
                flow_windows=tuple(int(window) for window in features_cfg["flow_windows"]),
                book_window=int(features_cfg["book_window"]),
                vol_window=int(features_cfg["vol_window"]),
                rel_volume_window=int(features_cfg["rel_volume_window"]),
                daily_atr_window=int(features_cfg["daily_atr_window"]),
                daily_ma_window=int(features_cfg["daily_ma_window"]),
            ),
            setups=SetupParams(
                entry_start=parse_hhmm(setups_cfg["entry_start"], "entry_start"),
                entry_end=parse_hhmm(setups_cfg["entry_end"], "entry_end"),
                cooldown_minutes=int(setups_cfg["cooldown_minutes"]),
                orb=dict(setups_cfg["orb"]),
                vwap_pullback=dict(setups_cfg["vwap_pullback"]),
                flow_surge=dict(setups_cfg["flow_surge"]),
            ),
            exits=ExitParams(
                hard_stop_atr=float(exits_cfg["hard_stop_atr"]),
                trail_atr=float(exits_cfg["trail_atr"]),
                trail_min_pct=float(exits_cfg["trail_min_pct"]),
                trail_max_pct=float(exits_cfg["trail_max_pct"]),
                breakeven_trigger_atr=float(exits_cfg["breakeven_trigger_atr"]),
                tighten_trigger_atr=float(exits_cfg["tighten_trigger_atr"]),
                tighten_trail_atr=float(exits_cfg["tighten_trail_atr"]),
                target_atr=float(exits_cfg["target_atr"]),
                trend_exit=bool(exits_cfg["trend_exit"]),
            ),
            entry=EntryParams(
                min_expected_return=float(entry_cfg["min_expected_return"]),
                min_win_prob=float(entry_cfg["min_win_prob"]),
                min_win_return=float(entry_cfg["min_win_return"]),
            ),
        )
    except KeyError as e:
        raise ConfigError(f"strategy.yaml 에 필수 항목이 없습니다: {e}") from e

    # 값 검증: 창 길이·시각 순서·청산 규칙 범위 (잘못된 설정으로 조용히 이상하게 도는 것을 막는다)
    feature_params = strategy.features
    windows = [feature_params.atr_window, feature_params.opening_range_minutes, feature_params.book_window,
               feature_params.vol_window, feature_params.rel_volume_window, feature_params.daily_atr_window,
               feature_params.daily_ma_window, *feature_params.return_windows, *feature_params.flow_windows]
    if any(window <= 0 for window in windows):
        raise ConfigError("피처 창 길이는 양수여야 합니다")
    if strategy.entry.min_win_return < 0:
        raise ConfigError("min_win_return 은 0 이상이어야 합니다")
    if not strategy.setups.entry_start < strategy.setups.entry_end:
        raise ConfigError("entry_start 는 entry_end 보다 앞서야 합니다")
    exit_params = strategy.exits
    if exit_params.hard_stop_atr <= 0:
        raise ConfigError("hard_stop_atr 는 양수여야 합니다 (초기 손절은 항상 있어야 한다)")
    if min(exit_params.trail_atr, exit_params.breakeven_trigger_atr, exit_params.tighten_trigger_atr,
           exit_params.tighten_trail_atr, exit_params.target_atr) < 0:
        raise ConfigError("청산 규칙 값은 0 이상이어야 합니다")
    if not 0 < exit_params.trail_min_pct <= exit_params.trail_max_pct < 1:
        raise ConfigError("0 < trail_min_pct ≤ trail_max_pct < 1 이어야 합니다")
    if exit_params.tighten_trigger_atr > 0 and exit_params.tighten_trail_atr > exit_params.trail_atr:
        raise ConfigError("tighten_trail_atr 는 trail_atr 이하여야 합니다 (조임은 폭을 줄이기만 한다)")
    return strategy


@dataclass(frozen=True)
class ModelSpec:
    """메타 모델 설정."""

    type: str
    params: dict[str, Any]
    random_state: int
    clip_quantiles: tuple[float, float]


@dataclass(frozen=True)
class WalkForward:
    """워크포워드 분할 설정 (거래일 단위)."""

    train_days: int
    test_days: int
    step_days: int
    embargo_days: int
    expanding: bool
    min_train_events: int


def load_model_config(config_dir: Path | None = None) -> tuple[ModelSpec, WalkForward]:
    """model.yaml 을 읽는다. 검증: 분할 길이 양수, embargo ≥ 0, 0 ≤ 하위 분위수 < 상위 분위수 ≤ 1."""
    data = _read_yaml("model.yaml", config_dir)
    try:
        model_cfg, split_cfg = data["model"], data["walk_forward"]
        quantiles = tuple(float(value) for value in model_cfg["clip_quantiles"])
        spec = ModelSpec(type=str(model_cfg["type"]), params=dict(model_cfg["params"]),
                         random_state=int(model_cfg["random_state"]), clip_quantiles=(quantiles[0], quantiles[1]))
        walk_forward = WalkForward(train_days=int(split_cfg["train_days"]), test_days=int(split_cfg["test_days"]),
                                   step_days=int(split_cfg["step_days"]), embargo_days=int(split_cfg["embargo_days"]),
                                   expanding=bool(split_cfg["expanding"]),
                                   min_train_events=int(split_cfg["min_train_events"]))
    except (KeyError, IndexError) as e:
        raise ConfigError(f"model.yaml 에 필수 항목이 없습니다: {e}") from e
    if spec.type != "hgb":
        raise ConfigError(f"지원하지 않는 모델 종류입니다: {spec.type}")
    if not 0 <= spec.clip_quantiles[0] < spec.clip_quantiles[1] <= 1:
        raise ConfigError("clip_quantiles 는 0 ≤ 하위 < 상위 ≤ 1 이어야 합니다")
    if (min(walk_forward.train_days, walk_forward.test_days, walk_forward.step_days) <= 0
            or walk_forward.embargo_days < 0):
        raise ConfigError("walk_forward 길이는 양수, embargo_days 는 0 이상이어야 합니다")
    return spec, walk_forward
