"""거래비용·호가단위·가격제한 (학습 라벨·백테스트 공용, 나중에 거래 모듈도 쓴다).

- 설정: config/costs.yaml (load_costs). 세율·수수료·슬리피지·호가단위 표를 코드에 박지 않는다
- 가격은 원 단위 정수(int), 수량은 주 단위 정수. 반올림 방향은 부르는 쪽이 항상 명시한다
- 수수료·거래세는 원 미만 절사(floor)한다 (국내 증권사·거래세 관행. 실계좌 체결 내역과 대조해 확인한다)
- 슬리피지는 체결가를 불리한 방향으로 slippage_ticks 틱 옮겨 반영한다
- DB 테이블은 읽거나 쓰지 않는다
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from mps.common.config import ConfigError, read_config

# 체결 방향 (롱 전용이라 매수 = 진입, 매도 = 청산)
Side = Literal["buy", "sell"]
# 호가단위에 맞추는 방향
RoundMode = Literal["down", "up", "nearest"]

# 부동소수 오차(예: 49999.99999999)를 정리하는 자릿수 (1e-6원)
_DECIMALS = 6


@dataclass(frozen=True)
class TickBand:
    """호가단위 표 한 구간: 가격이 below 미만이면 tick (원). 마지막 구간은 below=None."""

    below: int | None
    tick: int


@dataclass(frozen=True)
class Costs:
    """config/costs.yaml 내용. 비율은 소수."""

    sell_tax_rate: float
    commission_rate: float
    slippage_ticks: int
    price_limit_rate: float
    max_participation_rate: float
    tick_size_table: tuple[TickBand, ...]


def load_costs(config_dir: Path | None = None) -> Costs:
    """costs.yaml 을 읽어 검증한다. 예외: 값이 범위를 벗어나거나 호가단위 표가 틀리면 ConfigError."""
    data = read_config("costs.yaml", config_dir)
    try:
        bands = tuple(TickBand(None if band["below"] is None else int(band["below"]), int(band["tick"]))
                      for band in data["tick_size_table"])
        costs = Costs(
            sell_tax_rate=float(data["sell_tax_rate"]),
            commission_rate=float(data["commission_rate"]),
            slippage_ticks=int(data["slippage_ticks"]),
            price_limit_rate=float(data["price_limit_rate"]),
            max_participation_rate=float(data["max_participation_rate"]),
            tick_size_table=bands,
        )
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"costs.yaml 형식 오류: {e}") from e
    for name in ("sell_tax_rate", "commission_rate", "price_limit_rate"):
        if not 0 <= getattr(costs, name) < 1:
            raise ConfigError(f"costs.yaml {name} 는 0 이상 1 미만이어야 합니다")
    if costs.slippage_ticks < 0 or not 0 < costs.max_participation_rate <= 1:
        raise ConfigError("costs.yaml slippage_ticks ≥ 0, 0 < max_participation_rate ≤ 1 이어야 합니다")
    _check_table(bands)
    return costs


def _check_table(table: Sequence[TickBand]) -> None:
    """구간 상한이 오름차순이고 마지막만 상한이 없는지, 경계 가격이 다음 구간 호가단위의 배수인지."""
    if not table or table[-1].below is not None or any(band.below is None for band in table[:-1]):
        raise ConfigError("호가단위 표의 마지막 구간만 below: null 이어야 합니다")
    uppers = [band.below for band in table[:-1]]
    if uppers != sorted(uppers) or len(set(uppers)) != len(uppers):
        raise ConfigError("호가단위 표의 below 는 오름차순이어야 합니다")
    # 경계 가격(예: 50,000)이 위 구간의 유효 가격이어야 round_to_tick 의 구간 판정이 일관된다
    for band, upper_band in zip(table[:-1], table[1:]):
        if band.tick <= 0 or band.below % upper_band.tick != 0:  # type: ignore[operator]
            raise ConfigError(f"호가단위 표 경계 {band.below} 가 위 구간 호가단위의 배수가 아닙니다")


# ----- 호가단위 -----

def tick_size(price: int, table: Sequence[TickBand]) -> int:
    """가격 price(원, 양수)에 적용되는 호가단위(원)."""
    if price <= 0:
        raise ValueError(f"가격은 양수여야 합니다: {price}")
    for band in table:
        if band.below is None or price < band.below:
            return band.tick
    raise ValueError("호가단위 표의 마지막 구간은 상한이 없어야 합니다")


def is_valid_price(price: int, table: Sequence[TickBand]) -> bool:
    """price 가 해당 구간 호가단위의 배수이면 True."""
    return price > 0 and price % tick_size(price, table) == 0


def round_to_tick(price: float, table: Sequence[TickBand], mode: RoundMode) -> int:
    """가격을 호가단위 배수로 맞춘다. 출력: 유효 가격 (원).

    - "down": price 이하 중 가장 큰 유효 가격 (1원 아래로 가면 가장 작은 유효 가격)
    - "up": price 이상 중 가장 작은 유효 가격
    - "nearest": 더 가까운 쪽, 같은 거리면 "down" (보수적)
    """
    if price <= 0:
        raise ValueError(f"가격은 양수여야 합니다: {price}")
    clean = round(float(price), _DECIMALS)
    if mode == "down":
        floor_price = max(int(math.floor(clean)), 1)
        tick = tick_size(floor_price, table)
        rounded = (floor_price // tick) * tick
        return rounded if rounded > 0 else tick
    if mode == "up":
        ceil_price = int(math.ceil(clean))
        tick = tick_size(ceil_price, table)
        # -(-a // b): 정수 올림 나눗셈
        return -(-ceil_price // tick) * tick
    if mode == "nearest":
        below = round_to_tick(clean, table, "down")
        above = round_to_tick(clean, table, "up")
        return below if (clean - below) <= (above - clean) else above
    raise ValueError(f"알 수 없는 반올림 방향입니다: {mode!r}")


def shift_ticks(price: int, n: int, table: Sequence[TickBand]) -> int:
    """유효 가격 price 에서 n 틱 이동한 가격 (n>0 위, n<0 아래). 구간 경계를 넘으면 그 구간의 호가단위를 쓴다."""
    if not is_valid_price(price, table):
        raise ValueError(f"호가단위에 맞지 않는 가격입니다: {price}")
    current = price
    # 경계를 넘을 때 호가단위가 바뀌므로 한 번에 n×틱 으로 계산하지 않는다
    for _ in range(abs(n)):
        if n > 0:
            current += tick_size(current, table)
        else:
            if current - 1 <= 0:
                raise ValueError("가격이 0 이하로 내려갑니다")
            # 바로 아래 가격이 속한 구간의 호가단위만큼 내린다 (50,000 → 49,950)
            current -= tick_size(current - 1, table)
    return current


def price_limits(prev_close: int, limit_rate: float, table: Sequence[TickBand]) -> tuple[int, int]:
    """전일 종가 기준 (하한가, 상한가), 원.

    제한폭 안쪽으로 맞춘다(상한 내림, 하한 올림). KRX 산식(기준가격·절사)과 한두 틱 다를 수 있는 보수적 근사다.
    """
    if prev_close <= 0:
        raise ValueError("전일 종가는 양수여야 합니다")
    upper = round_to_tick(prev_close * (1 + limit_rate), table, "down")
    lower = round_to_tick(prev_close * (1 - limit_rate), table, "up")
    return lower, upper


def tick_size_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """정수 가격 배열(모두 양수)의 호가단위 배열 (대량 라벨 계산용)."""
    values = np.asarray(prices, dtype=np.int64)
    if (values <= 0).any():
        raise ValueError("가격은 양수여야 합니다")
    uppers = np.array([band.below for band in table[:-1]], dtype=np.int64)
    ticks = np.array([band.tick for band in table], dtype=np.int64)
    # price < below 인 첫 구간 = searchsorted(side="right"). 경계와 같은 가격은 위 구간
    return ticks[np.searchsorted(uppers, values, side="right")]


def round_down_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """실수 가격 배열을 각 가격 이하 최대 유효 가격으로 내린다 (round_to_tick "down" 의 벡터판)."""
    floors = np.maximum(np.floor(np.round(np.asarray(prices, dtype=np.float64), _DECIMALS)).astype(np.int64), 1)
    ticks = tick_size_array(floors, table)
    rounded = (floors // ticks) * ticks
    return np.where(rounded > 0, rounded, ticks)


def round_up_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """실수 가격 배열을 각 가격 이상 최소 유효 가격으로 올린다 (round_to_tick "up" 의 벡터판)."""
    ceils = np.maximum(np.ceil(np.round(np.asarray(prices, dtype=np.float64), _DECIMALS)).astype(np.int64), 1)
    ticks = tick_size_array(ceils, table)
    return -(-ceils // ticks) * ticks


def shift_ticks_array(prices: np.ndarray, n: int, table: Sequence[TickBand]) -> np.ndarray:
    """유효 가격 배열을 n 틱 옮긴다 (shift_ticks 의 벡터판, 슬리피지용 작은 n 가정)."""
    current = np.asarray(prices, dtype=np.int64).copy()
    for _ in range(abs(n)):
        if n > 0:
            current = current + tick_size_array(current, table)
        else:
            current = current - tick_size_array(np.maximum(current - 1, 1), table)
    if (current <= 0).any():
        raise ValueError("가격이 0 이하로 내려갑니다")
    return current


# ----- 비용 -----

def _floor_won(value: float) -> int:
    """원 미만 절사. 1e-6원에서 오차를 정리한 뒤 내린다 (149.9999999 → 149 로 잘못 내려가는 것 방지)."""
    return int(math.floor(round(value, _DECIMALS)))


def slipped_price(price: int, side: Side, costs: Costs) -> int:
    """슬리피지를 반영한 체결가. 매수는 위로, 매도는 아래로 (항상 불리한 방향)."""
    shift = costs.slippage_ticks if side == "buy" else -costs.slippage_ticks
    return shift_ticks(price, shift, costs.tick_size_table)


@dataclass(frozen=True)
class Fill:
    """한쪽 체결의 금액 내역 (원). cash_flow: 매수 음수, 매도 양수."""

    side: Side
    price: int
    qty: int
    notional: int
    commission: int
    tax: int
    cash_flow: int


def fill_cost(side: Side, price: int, qty: int, costs: Costs) -> Fill:
    """체결가 price(슬리피지 반영 후), 수량 qty 한쪽 체결의 비용 내역."""
    if qty <= 0:
        raise ValueError(f"수량은 양수여야 합니다: {qty}")
    notional = price * qty
    commission = _floor_won(notional * costs.commission_rate)
    # 거래세는 매도에만 붙는다
    tax = _floor_won(notional * costs.sell_tax_rate) if side == "sell" else 0
    cash_flow = -(notional + commission) if side == "buy" else notional - commission - tax
    return Fill(side, price, qty, notional, commission, tax, cash_flow)


@dataclass(frozen=True)
class RoundTrip:
    """매수→매도 왕복 손익 (원). net_return 은 진입 체결 금액 대비 비율."""

    entry: Fill
    exit: Fill
    gross_pnl: int
    total_cost: int
    net_pnl: int
    net_return: float


def round_trip(entry_price: int, exit_price: int, qty: int, costs: Costs) -> RoundTrip:
    """롱 왕복 손익. entry_price·exit_price 는 실제 체결가(슬리피지 반영 후)."""
    entry = fill_cost("buy", entry_price, qty, costs)
    exit_ = fill_cost("sell", exit_price, qty, costs)
    gross = (exit_price - entry_price) * qty
    total_cost = entry.commission + exit_.commission + exit_.tax
    net = gross - total_cost
    return RoundTrip(entry, exit_, gross, total_cost, net, net / entry.notional)


def net_return_rate(entry_price: np.ndarray | float, exit_price: np.ndarray | float,
                    costs: Costs) -> np.ndarray | float:
    """체결가 기준 롱 왕복 순수익률 (비율, 원 미만 절사 없음). 라벨용 벡터 계산.

    (청산가×(1−수수료−거래세) − 진입가×(1+수수료)) / 진입가. 원 미만 절사는 백테스트(round_trip)가 반영한다.
    """
    commission, tax = costs.commission_rate, costs.sell_tax_rate
    return (np.asarray(exit_price) * (1 - commission - tax) - np.asarray(entry_price) * (1 + commission)) \
        / np.asarray(entry_price)


def breakeven_sell_price(entry_price: int, costs: Costs) -> int:
    """매도 슬리피지까지 빼고도 순손익이 0 이상인 가장 낮은 손절가 (원, 유효 가격).

    본전 손절(청산 규칙 ③)에 쓴다. 손절가에서 slippage_ticks 틱 아래로 체결된다고 보고 그 체결가가 비용 본전 이상이 되게 한다.
    """
    commission, tax = costs.commission_rate, costs.sell_tax_rate
    # 체결가 x 에서 순손익 0: x×(1−c−t) = 진입가×(1+c)
    fill_floor = round_to_tick(entry_price * (1 + commission) / (1 - commission - tax), costs.tick_size_table, "up")
    return shift_ticks(fill_floor, costs.slippage_ticks, costs.tick_size_table)
