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
            initial_price={str(k): int(v) for k, v in (data.get("initial_price") or {}).items()},
            default_initial_price=int(data["default_initial_price"]),
            daily_vol=float(data["daily_vol"]),
            overnight_gap_vol=float(data["overnight_gap_vol"]),
            open_mult=float(data["open_mult"]),
            close_mult=float(data["close_mult"]),
            shape_decay_minutes=float(data["shape_decay_minutes"]),
            regimes={str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in data["regimes"].items()},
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

    probs = [r.get("prob", 0.0) for r in cfg.regimes.values()]
    if set(cfg.regimes) != {"trend", "range", "volatile"} or abs(sum(probs) - 1) > 1e-9:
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
    x, w = np.polynomial.hermite_e.hermegauss(64)
    var_i = float(np.sum(w * np.tanh(cfg.imbalance_vol * x) ** 2) / np.sum(w))
    ratio = cfg.signal_strength**2 * var_i * (1 + phi) / (1 - phi)
    return float(1.0 / np.sqrt(1.0 + ratio))


def _round_nearest_array(prices: np.ndarray, costs: Costs) -> np.ndarray:
    down = round_down_array(prices, costs.tick_size_table)
    up = np.where(down < prices, down + tick_size_array(down, costs.tick_size_table), down)
    return np.where(prices - down <= up - prices, down, up)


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
    n_cont = int((calendar.closing_auction_start(day) - calendar.session_open(day)).total_seconds())
    n_total = int((calendar.session_close(day) - calendar.session_open(day)).total_seconds())

    lower, upper = price_limits(prev_close, costs.price_limit_rate, table)
    upper_bid = shift_ticks(upper, -1, table)

    # 레짐
    names = ["trend", "range", "volatile"]
    regime = str(rng.choice(names, p=[cfg.regimes[n]["prob"] for n in names]))
    drift = 0.0
    kappa = 0.0
    vol_mult = 1.0
    if regime == "trend":
        drift = float(rng.choice([-1.0, 1.0])) * cfg.regimes["trend"]["daily_drift"] / n_cont
    elif regime == "range":
        kappa = cfg.regimes["range"]["reversion_per_min"] / 60.0
    else:
        vol_mult = cfg.regimes["volatile"]["vol_mult"]

    # U자 배수 (동시호가 구간은 직전 값 유지)
    t = np.arange(n_total, dtype=np.float64)
    tau = cfg.shape_decay_minutes * 60.0
    tc = np.minimum(t, n_cont - 1)
    shape = 1 + (cfg.open_mult - 1) * np.exp(-tc / tau) + (cfg.close_mult - 1) * np.exp(-(n_cont - 1 - tc) / tau)
    shape = shape / shape[:n_cont].mean()
    sigma = cfg.daily_vol / np.sqrt(n_cont) * np.sqrt(shape) * vol_mult

    # 잠재 불균형
    phi = 0.5 ** (1.0 / cfg.imbalance_halflife_seconds)
    z = lfilter([1.0], [1.0, -phi], rng.standard_normal(n_total) * cfg.imbalance_vol * np.sqrt(1 - phi**2))
    imb = np.tanh(z)

    # 로그가격 (시가 기준)
    gap = rng.normal(0.0, cfg.overnight_gap_vol)
    p0 = float(np.clip(prev_close * np.exp(gap), lower, upper))
    m = signal_variance_scale(cfg)
    inputs = drift + m * (cfg.signal_strength * sigma * imb + sigma * rng.standard_normal(n_total))
    x = np.empty(n_total)
    x[0] = 0.0
    x[1:] = lfilter([1.0], [1.0, -(1.0 - kappa)], inputs[:-1])
    fair = np.clip(p0 * np.exp(x), lower, upper_bid)

    bid = round_down_array(fair, table)
    bid = np.clip(bid, lower, upper_bid)
    ask = bid + tick_size_array(bid, table)

    # 체결 (접속매매 구간)
    open_price = round_to_tick(p0, table, "nearest")
    counts = rng.poisson(cfg.trades_per_second * shape[:n_cont])
    counts[0] = 0  # 09:00:00 은 시가 단일가 체결만
    sec = np.repeat(np.arange(n_cont), counts)
    offs = np.sort(rng.random(sec.size))  # 같은 초 안의 순서만 의미 있게 정렬
    order = np.lexsort((offs, sec))
    sec, offs = sec[order], offs[order]
    p_buy = 0.5 + 0.5 * cfg.flow_coupling * imb[sec]
    side = np.where(rng.random(sec.size) < p_buy, 1, -1).astype(np.int8)
    price = np.where(side == 1, ask[sec], bid[sec])
    qty = rng.geometric(1.0 / cfg.qty_mean, sec.size).astype(np.int64)
    ts = open_ns + (sec * _NS + (offs * (_NS - 1)).astype(np.int64))

    close_fair = float(fair[-1])
    close_price = int(np.clip(round_to_tick(close_fair, table, "nearest"), lower, upper))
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
    snap = np.arange(0, n_cont, cfg.snapshot_seconds)
    book: dict[str, np.ndarray] = {"ts": open_ns + snap * _NS}
    a_px, b_px = ask[snap], bid[snap]
    c = cfg.book_imbalance_coupling
    shape_q = cfg.book_qty_mean
    for i in range(1, BOOK_LEVELS + 1):
        if i > 1:
            a_px = a_px + tick_size_array(a_px, table)
            b_px = np.maximum(b_px - tick_size_array(np.maximum(b_px - 1, 1), table), 1)
        book[f"ask_px_{i}"] = a_px
        book[f"ask_qty_{i}"] = rng.gamma(4.0, shape_q / 4.0 * (1 - c * imb[snap])).astype(np.int64)
        book[f"bid_px_{i}"] = b_px
        book[f"bid_qty_{i}"] = rng.gamma(4.0, shape_q / 4.0 * (1 + c * imb[snap])).astype(np.int64)
    book["symbol"] = np.full(snap.size, symbol, dtype=object)
    ob = pd.DataFrame(book)[list(ORDERBOOK_COLUMNS)]

    return SyntheticDay(
        symbol=symbol,
        day=day,
        ticks=validate_ticks(ticks),
        orderbook=validate_orderbook(ob),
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
    days: list[dt.date] = []
    d = cfg.start_date if calendar.is_trading_day(cfg.start_date) else calendar.next_trading_day(cfg.start_date)
    while len(days) < cfg.n_days:
        days.append(d)
        d = calendar.next_trading_day(d)

    rngs = {s: np.random.default_rng([cfg.seed, zlib.crc32(s.encode())]) for s in symbols}
    prev = {s: cfg.initial_price.get(s, cfg.default_initial_price) for s in symbols}
    prev = {s: round_to_tick(p, costs.tick_size_table, "nearest") for s, p in prev.items()}
    for day in days:
        for s in symbols:
            out = generate_day(rngs[s], s, day, prev[s], cfg, costs, calendar)
            prev[s] = out.close_price
            yield out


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
    symbols = [s.code for s in load_symbols(config_dir)]

    tick_dir, book_dir = paths["raw_ticks"], paths["raw_orderbook"]
    manifest = paths["raw"] / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"이미 생성된 variant 입니다 (덮어쓰지 않음): {paths.base}")

    days = list(generate(cfg, symbols, costs, calendar))
    clash = [(d.symbol, d.day) for d in days if has_day(tick_dir, d.symbol, d.day) or has_day(book_dir, d.symbol, d.day)]
    if clash:
        raise FileExistsError(f"이미 데이터가 있는 일자가 있습니다 (덮어쓰지 않음): {clash[:3]} ...")

    n_ticks = 0
    for d in days:
        append_part(d.ticks, tick_dir, d.symbol, d.day)
        append_part(d.orderbook, book_dir, d.symbol, d.day)
        n_ticks += len(d.ticks)

    info = {
        "variant": variant,
        "symbols": symbols,
        "first_day": days[0].day.isoformat(),
        "last_day": days[-1].day.isoformat(),
        "n_days": cfg.n_days,
        "config": {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in cfg.__dict__.items()},
        "regimes": {f"{d.symbol}:{d.day.isoformat()}": d.regime for d in days},
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    return {"base": str(paths.base), "days": cfg.n_days, "symbols": symbols, "ticks": n_ticks}
