"""가상 체결·호가 데이터 생성기.

KIS 수집 전까지 파이프라인을 끝까지 검증하기 위한 데이터를 만든다. 출력 스키마는 실제 수집기와 같다
(mps.collect.schema). 이 데이터의 성과는 실전 성과와 아무 관계가 없다.

모델 (1초 격자)
- 잠재 수급 불균형 I_t ∈ (-1, 1): AR(1) 과정의 tanh. 호가 잔량 비대칭과 매수 주도 체결 비율에 드러난다
- 로그가격 x_t (시가 기준): x_{t+1} = (1-κ)x_t + μ + m·(s·σ_t·I_t + σ_t·ε_t)
  - μ: 추세 레짐 드리프트, κ: 횡보 레짐 회귀 강도, s: signal_strength, σ_t: U자 변동성
  - m: 신호 항까지 합한 하루 분산이 daily_vol² 이 되도록 맞추는 배수 (signal_variance_scale)
    I_t 는 반감기가 길어 하루 동안 누적되므로, m 없이 s 를 키우면 일 변동성이 설정값보다 커진다
  - I_t 는 시점 t 의 호가에 이미 보이므로, 그 값이 t 이후 가격에 영향을 주는 것은 인과적이다
- 가격은 항상 호가단위 배수이고 전일 종가 기준 상하한가 안에 있다
- 시가: 09:00:00 단일가 체결 1건, 종가: 15:30:00 단일가 체결 1건, 동시호가 구간에는 체결이 없다
"""

from __future__ import annotations

import datetime as dt
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from mps.collect.schema import BOOK_LEVELS, ORDERBOOK_COLUMNS, validate_orderbook, validate_ticks
from mps.common.calendar import TradingCalendar
from mps.common.config import ConfigError, Costs, read_config
from mps.common.ticks import price_limits, round_down_array, round_to_tick, shift_ticks, tick_size_array
from mps.common.timeutil import to_epoch_ns

_NS = 1_000_000_000


@dataclass(frozen=True)
class SyntheticConfig:
    """가상 데이터 생성 설정 (config/synthetic.yaml). 비율은 소수, 가격은 원."""

    seed: int
    start_date: dt.date
    n_days: int
    initial_price: dict[str, int]
    default_initial_price: int
    daily_vol: float
    overnight_gap_vol: float
    open_mult: float
    close_mult: float
    shape_decay_minutes: float
    regimes: dict[str, dict[str, float]]
    trades_per_second: float
    qty_mean: float
    imbalance_halflife_seconds: float
    imbalance_vol: float
    signal_strength: float
    flow_coupling: float
    book_imbalance_coupling: float
    book_qty_mean: float
    snapshot_seconds: int


def load_synthetic_config(config_dir: Path | None = None, **overrides: object) -> SyntheticConfig:
    """synthetic.yaml 을 읽는다. overrides 로 일부 값을 바꿀 수 있다 (예: signal_strength=0.0).

    검증: 레짐 확률 합 1, 양수여야 하는 값은 양수, 0 ≤ 결합 계수 ≤ 1
    """
    data = dict(read_config("synthetic.yaml", config_dir))
    data.update(overrides)
    try:
        cfg = SyntheticConfig(
            seed=int(data["seed"]),
            start_date=dt.date.fromisoformat(str(data["start_date"])),
            n_days=int(data["n_days"]),
            initial_price={str(symbol): int(price) for symbol, price in (data.get("initial_price") or {}).items()},
            default_initial_price=int(data["default_initial_price"]),
            daily_vol=float(data["daily_vol"]),
            overnight_gap_vol=float(data["overnight_gap_vol"]),
            open_mult=float(data["open_mult"]),
            close_mult=float(data["close_mult"]),
            shape_decay_minutes=float(data["shape_decay_minutes"]),
            regimes={str(regime): {key: float(value) for key, value in params.items()}
                     for regime, params in data["regimes"].items()},
            trades_per_second=float(data["trades_per_second"]),
            qty_mean=float(data["qty_mean"]),
            imbalance_halflife_seconds=float(data["imbalance_halflife_seconds"]),
            imbalance_vol=float(data["imbalance_vol"]),
            signal_strength=float(data["signal_strength"]),
            flow_coupling=float(data["flow_coupling"]),
            book_imbalance_coupling=float(data["book_imbalance_coupling"]),
            book_qty_mean=float(data["book_qty_mean"]),
            snapshot_seconds=int(data["snapshot_seconds"]),
        )
    except KeyError as e:
        raise ConfigError(f"synthetic.yaml 에 필수 항목이 없습니다: {e}") from e

    regime_probs = [regime.get("prob", 0.0) for regime in cfg.regimes.values()]
    if set(cfg.regimes) != {"trend", "range", "volatile"} or abs(sum(regime_probs) - 1) > 1e-9:
        raise ConfigError("regimes 는 trend/range/volatile 이고 prob 합이 1 이어야 합니다")
    for name in ("n_days", "daily_vol", "trades_per_second", "qty_mean", "imbalance_halflife_seconds",
                 "book_qty_mean", "snapshot_seconds", "default_initial_price"):
        if getattr(cfg, name) <= 0:
            raise ConfigError(f"{name} 는 양수여야 합니다")
    for name in ("flow_coupling", "book_imbalance_coupling"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ConfigError(f"{name} 는 0 이상 1 이하여야 합니다")
    if cfg.signal_strength < 0:
        raise ConfigError("signal_strength 는 0 이상이어야 합니다")
    return cfg


@dataclass(frozen=True)
class SyntheticDay:
    """하루치 생성 결과."""

    symbol: str
    day: dt.date
    ticks: pd.DataFrame
    orderbook: pd.DataFrame
    open_price: int
    close_price: int
    regime: str  # 진단용 정답 정보. 피처로 쓰지 않는다


def signal_variance_scale(cfg: SyntheticConfig) -> float:
    """신호 항을 넣어도 하루 분산이 daily_vol² 에 맞도록 충격 전체에 곱할 배수 m (무차원, 0 < m ≤ 1).

    근사: 하루 누적 신호 분산 / 잡음 분산 ≈ s² · Var(tanh z) · (1+φ)/(1−φ), z ~ N(0, imbalance_vol²)
    (I_t 의 자기상관을 z 의 AR(1) 계수 φ 로 근사한다). m = 1 / sqrt(1 + 이 비율)
    """
    if cfg.signal_strength == 0:
        return 1.0
    phi = 0.5 ** (1.0 / cfg.imbalance_halflife_seconds)
    # Var(tanh z) 를 가우스-에르미트 구적법(64점)으로 계산한다: z ~ N(0, imbalance_vol²)
    nodes, weights = np.polynomial.hermite_e.hermegauss(64)
    var_imbalance = float(np.sum(weights * np.tanh(cfg.imbalance_vol * nodes) ** 2) / np.sum(weights))
    ratio = cfg.signal_strength**2 * var_imbalance * (1 + phi) / (1 - phi)
    return float(1.0 / np.sqrt(1.0 + ratio))


def _round_nearest_array(prices: np.ndarray, costs: Costs) -> np.ndarray:
    """가격 배열을 가까운 유효 가격으로 (같은 거리면 아래). round_to_tick "nearest" 의 벡터판."""
    below = round_down_array(prices, costs.tick_size_table)
    above = np.where(below < prices, below + tick_size_array(below, costs.tick_size_table), below)
    return np.where(prices - below <= above - prices, below, above)


def generate_day(
    rng: np.random.Generator,
    symbol: str,
    day: dt.date,
    prev_close: int,
    cfg: SyntheticConfig,
    costs: Costs,
    calendar: TradingCalendar,
) -> SyntheticDay:
    """한 종목 하루치 체결·호가를 만든다.

    입력: rng, symbol, day (거래일), prev_close (전일 종가, 원), cfg, costs (호가단위·가격제한), calendar
    출력: SyntheticDay (스키마 검증을 통과한 DataFrame)
    """
    if not calendar.is_trading_day(day):
        raise ValueError(f"거래일이 아닙니다: {day}")
    table = costs.tick_size_table
    open_ns = to_epoch_ns(calendar.session_open(day))
    # 초 단위 시뮬레이션: 접속매매 구간(09:00~15:20) 초 수와 장 전체(09:00~15:30) 초 수
    n_continuous_seconds = int((calendar.closing_auction_start(day) - calendar.session_open(day)).total_seconds())
    n_session_seconds = int((calendar.session_close(day) - calendar.session_open(day)).total_seconds())

    # 가격은 상·하한가 안에서만 움직인다. 매수호가는 상한가보다 한 틱 아래가 최대 (매도호가가 그 위에 있어야 하므로)
    lower_limit, upper_limit = price_limits(prev_close, costs.price_limit_rate, table)
    max_bid = shift_ticks(upper_limit, -1, table)

    # 레짐: 하루의 성격을 하나 뽑는다 (추세 / 횡보(평균 회귀) / 고변동)
    regime_names = ["trend", "range", "volatile"]
    regime = str(rng.choice(regime_names, p=[cfg.regimes[name]["prob"] for name in regime_names]))
    drift = 0.0
    kappa = 0.0
    vol_mult = 1.0
    if regime == "trend":
        drift = float(rng.choice([-1.0, 1.0])) * cfg.regimes["trend"]["daily_drift"] / n_continuous_seconds
    elif regime == "range":
        kappa = cfg.regimes["range"]["reversion_per_min"] / 60.0
    else:
        vol_mult = cfg.regimes["volatile"]["vol_mult"]

    # U자 배수: 장 초반·후반에 변동성과 체결이 많고 점심에 적은 모양 (동시호가 구간은 직전 값 유지)
    seconds_from_open = np.arange(n_session_seconds, dtype=np.float64)
    tau = cfg.shape_decay_minutes * 60.0   # 초반·후반 효과가 줄어드는 시간 상수 (초)
    continuous_seconds = np.minimum(seconds_from_open, n_continuous_seconds - 1)
    open_effect = (cfg.open_mult - 1) * np.exp(-continuous_seconds / tau)
    close_effect = (cfg.close_mult - 1) * np.exp(-(n_continuous_seconds - 1 - continuous_seconds) / tau)
    shape = 1 + open_effect + close_effect
    # 평균이 1 이 되게 맞춰 하루 전체 분산이 daily_vol² 이 되게 한다
    shape = shape / shape[:n_continuous_seconds].mean()
    # 초당 로그수익률 표준편차
    sigma = cfg.daily_vol / np.sqrt(n_continuous_seconds) * np.sqrt(shape) * vol_mult

    # 잠재 매수·매도 불균형: AR(1) 과정 z 를 tanh 로 −1~+1 에 눌러 넣는다
    # phi = 한 초 뒤에 남는 비율 (반감기 imbalance_halflife_seconds)
    phi = 0.5 ** (1.0 / cfg.imbalance_halflife_seconds)
    innovations = rng.standard_normal(n_session_seconds) * cfg.imbalance_vol * np.sqrt(1 - phi**2)
    z = lfilter([1.0], [1.0, -phi], innovations)
    imbalance = np.tanh(z)

    # 로그가격 (시가 기준)
    # 밤사이 갭으로 시가를 정한다
    gap = rng.normal(0.0, cfg.overnight_gap_vol)
    open_fair_price = float(np.clip(prev_close * np.exp(gap), lower_limit, upper_limit))
    # 초마다 충격 = 추세 + (불균형 신호 + 잡음) × 분산 보정 배수. 신호를 넣어도 하루 분산이 같게 맞춘다
    signal_scale = signal_variance_scale(cfg)
    noise = rng.standard_normal(n_session_seconds)
    inputs = drift + signal_scale * (cfg.signal_strength * sigma * imbalance + sigma * noise)
    # 누적: x[t] = (1−kappa)·x[t−1] + 충격[t−1]. kappa>0 이면 시가 쪽으로 되돌아가는 평균 회귀
    # 충격을 한 칸 늦게 반영해, t 초의 불균형이 t+1 초 가격에 나타나게 한다 (신호가 앞서고 가격이 따라감)
    log_price_change = np.empty(n_session_seconds)
    log_price_change[0] = 0.0
    log_price_change[1:] = lfilter([1.0], [1.0, -(1.0 - kappa)], inputs[:-1])
    fair = np.clip(open_fair_price * np.exp(log_price_change), lower_limit, max_bid)

    # 최우선 호가: 공정가 아래 유효 가격이 매수 1호가, 한 틱 위가 매도 1호가
    bid = round_down_array(fair, table)
    bid = np.clip(bid, lower_limit, max_bid)
    ask = bid + tick_size_array(bid, table)

    # 체결 (접속매매 구간)
    # 초마다 체결 건수 ~ 포아송(초당 평균 × U자 배수)
    open_price = round_to_tick(open_fair_price, table, "nearest")
    trade_counts = rng.poisson(cfg.trades_per_second * shape[:n_continuous_seconds])
    trade_counts[0] = 0  # 09:00:00 은 시가 단일가 체결만
    trade_seconds = np.repeat(np.arange(n_continuous_seconds), trade_counts)
    sub_second_offsets = np.sort(rng.random(trade_seconds.size))  # 같은 초 안의 순서만 의미 있게 정렬
    sort_order = np.lexsort((sub_second_offsets, trade_seconds))
    trade_seconds, sub_second_offsets = trade_seconds[sort_order], sub_second_offsets[sort_order]
    # 불균형이 매수 쪽이면 매수 주도 체결이 더 자주 나온다
    buy_probability = 0.5 + 0.5 * cfg.flow_coupling * imbalance[trade_seconds]
    side = np.where(rng.random(trade_seconds.size) < buy_probability, 1, -1).astype(np.int8)
    # 매수 주도는 매도호가에, 매도 주도는 매수호가에 체결된다
    price = np.where(side == 1, ask[trade_seconds], bid[trade_seconds])
    qty = rng.geometric(1.0 / cfg.qty_mean, trade_seconds.size).astype(np.int64)
    ts = open_ns + (trade_seconds * _NS + (sub_second_offsets * (_NS - 1)).astype(np.int64))

    # 시가·종가 단일가 체결 (side 0)
    close_fair = float(fair[-1])
    close_price = int(np.clip(round_to_tick(close_fair, table, "nearest"), lower_limit, upper_limit))
    open_qty = int(max(1, round(cfg.qty_mean * 40)))
    close_qty = int(max(1, round(qty.sum() * 0.05)))
    close_ns = to_epoch_ns(calendar.session_close(day))

    ticks = pd.DataFrame(
        {
            "ts": np.concatenate([[open_ns], ts, [close_ns]]),
            "symbol": symbol,
            "price": np.concatenate([[open_price], price, [close_price]]),
            "qty": np.concatenate([[open_qty], qty, [close_qty]]),
            "side": np.concatenate([[0], side, [0]]).astype(np.int8),
        }
    )

    # 호가 스냅샷 (접속매매 구간, snapshot_seconds 간격)
    snapshot_seconds = np.arange(0, n_continuous_seconds, cfg.snapshot_seconds)
    book: dict[str, np.ndarray] = {"ts": open_ns + snapshot_seconds * _NS}
    ask_level_price, bid_level_price = ask[snapshot_seconds], bid[snapshot_seconds]
    book_coupling = cfg.book_imbalance_coupling
    book_qty_mean = cfg.book_qty_mean
    for level in range(1, BOOK_LEVELS + 1):
        # 2단계부터는 한 틱씩 바깥으로 (매도는 위, 매수는 아래)
        if level > 1:
            ask_level_price = ask_level_price + tick_size_array(ask_level_price, table)
            bid_tick = tick_size_array(np.maximum(bid_level_price - 1, 1), table)
            bid_level_price = np.maximum(bid_level_price - bid_tick, 1)
        # 잔량 ~ 감마분포. 매수 불균형이면 매수 잔량이 두텁고 매도 잔량이 얇다
        snapshot_imbalance = imbalance[snapshot_seconds]
        book[f"ask_px_{level}"] = ask_level_price
        book[f"ask_qty_{level}"] = rng.gamma(
            4.0, book_qty_mean / 4.0 * (1 - book_coupling * snapshot_imbalance)).astype(np.int64)
        book[f"bid_px_{level}"] = bid_level_price
        book[f"bid_qty_{level}"] = rng.gamma(
            4.0, book_qty_mean / 4.0 * (1 + book_coupling * snapshot_imbalance)).astype(np.int64)
    book["symbol"] = np.full(snapshot_seconds.size, symbol, dtype=object)
    orderbook = pd.DataFrame(book)[list(ORDERBOOK_COLUMNS)]

    return SyntheticDay(
        symbol=symbol,
        day=day,
        ticks=validate_ticks(ticks),
        orderbook=validate_orderbook(orderbook),
        open_price=int(open_price),
        close_price=close_price,
        regime=regime,
    )


def generate(
    cfg: SyntheticConfig,
    symbols: list[str],
    costs: Costs,
    calendar: TradingCalendar,
) -> Iterator[SyntheticDay]:
    """설정 기간 동안 종목별 하루치 데이터를 차례로 만든다 (날짜 오름차순, 같은 날 종목 순서).

    같은 seed 와 설정이면 같은 결과가 나온다. 종목마다 독립 난수열을 쓴다.
    """
    # 시작일부터 거래일 n_days 개
    days: list[dt.date] = []
    day = cfg.start_date if calendar.is_trading_day(cfg.start_date) else calendar.next_trading_day(cfg.start_date)
    while len(days) < cfg.n_days:
        days.append(day)
        day = calendar.next_trading_day(day)

    # 종목마다 (seed, 종목코드 해시) 로 독립 난수열 → 종목을 더하거나 빼도 다른 종목 결과가 같다
    symbol_rngs = {symbol: np.random.default_rng([cfg.seed, zlib.crc32(symbol.encode())]) for symbol in symbols}
    # 첫날 전일 종가 = 설정 시작가 (호가단위에 맞춤). 다음 날부터는 생성된 종가를 이어 쓴다
    prev_close = {symbol: cfg.initial_price.get(symbol, cfg.default_initial_price) for symbol in symbols}
    prev_close = {symbol: round_to_tick(price, costs.tick_size_table, "nearest")
                  for symbol, price in prev_close.items()}
    for day in days:
        for symbol in symbols:
            synthetic_day = generate_day(symbol_rngs[symbol], symbol, day, prev_close[symbol], cfg, costs, calendar)
            prev_close[symbol] = synthetic_day.close_price
            yield synthetic_day


def run_generation(variant: str, config_dir: Path | None = None, **overrides: object) -> dict[str, object]:
    """가상 데이터를 만들어 synthetic/<variant>/raw/ 에 저장한다.

    입력: variant (실행별 폴더 이름), config_dir, overrides (synthetic.yaml 값 덮어쓰기)
    출력: 요약 dict (경로, 일수, 종목, 체결 건수)
    이미 데이터가 있는 종목·일자가 하나라도 있으면 아무것도 쓰지 않고 FileExistsError.
    생성 설정은 raw/manifest.json 으로 남긴다 (배타적 생성).
    """
    import json

    from mps.collect.storage import append_part, has_day
    from mps.common.config import SYNTHETIC, load_costs, load_paths, load_symbols

    cfg = load_synthetic_config(config_dir, **overrides)
    paths = load_paths(config_dir, dataset=SYNTHETIC, variant=variant)
    costs = load_costs(config_dir)
    calendar = TradingCalendar.from_config(config_dir)
    symbols = [symbol.code for symbol in load_symbols(config_dir)]

    tick_dir, book_dir = paths["raw_ticks"], paths["raw_orderbook"]
    manifest = paths["raw"] / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"이미 생성된 variant 입니다 (덮어쓰지 않음): {paths.base}")

    # 먼저 전부 만들어 보고, 하나라도 이미 있으면 아무것도 쓰지 않는다 (반쯤 섞인 variant 를 막는다)
    days = list(generate(cfg, symbols, costs, calendar))
    existing = [(synthetic_day.symbol, synthetic_day.day) for synthetic_day in days
                if has_day(tick_dir, synthetic_day.symbol, synthetic_day.day)
                or has_day(book_dir, synthetic_day.symbol, synthetic_day.day)]
    if existing:
        raise FileExistsError(f"이미 데이터가 있는 일자가 있습니다 (덮어쓰지 않음): {existing[:3]} ...")

    n_ticks = 0
    for synthetic_day in days:
        append_part(synthetic_day.ticks, tick_dir, synthetic_day.symbol, synthetic_day.day)
        append_part(synthetic_day.orderbook, book_dir, synthetic_day.symbol, synthetic_day.day)
        n_ticks += len(synthetic_day.ticks)

    info = {
        "variant": variant,
        "symbols": symbols,
        "first_day": days[0].day.isoformat(),
        "last_day": days[-1].day.isoformat(),
        "n_days": cfg.n_days,
        "config": {key: (value.isoformat() if isinstance(value, dt.date) else value)
                   for key, value in cfg.__dict__.items()},
        # 정답 레짐은 진단용으로만 남긴다 (피처로 쓰지 않는다)
        "regimes": {f"{synthetic_day.symbol}:{synthetic_day.day.isoformat()}": synthetic_day.regime
                    for synthetic_day in days},
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # "x" 모드: 이미 있으면 실패 (덮어쓰지 않음)
    with manifest.open("x", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=1)
    return {"base": str(paths.base), "days": cfg.n_days, "symbols": symbols, "ticks": n_ticks}
