"""호가단위와 가격 제한.

가격은 모두 원 단위 정수(int)로 다룬다. 호가단위 표는 config/costs.yaml 에서 읽은 값을 받는다.
반올림 방향은 호출하는 쪽이 항상 명시한다 (암묵적 반올림 없음).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from mps.common.config import TickBand

RoundMode = Literal["down", "up", "nearest"]


def tick_size(price: int, table: Sequence[TickBand]) -> int:
    """가격 price(원)에 적용되는 호가단위(원). price 는 양수여야 한다."""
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
    """가격을 호가단위 배수로 맞춘다.

    입력: price (원, 실수 허용), table, mode
      - "down": price 이하 중 가장 큰 유효 가격
      - "up": price 이상 중 가장 작은 유효 가격
      - "nearest": 더 가까운 쪽. 같은 거리면 "down"
    출력: 유효 가격 (원, int)
    구간 경계(예: 50,000)는 상위 구간 호가단위의 배수이므로 항상 유효 가격이다.
    """
    if price <= 0:
        raise ValueError(f"가격은 양수여야 합니다: {price}")
    # 부동소수 오차로 49999.9999 같은 값이 생기는 것을 막기 위해 1e-6원 단위로 정리
    p = round(float(price), 6)
    if mode == "down":
        floor_p = max(int(math.floor(p)), 1)
        t = tick_size(floor_p, table)
        down = (floor_p // t) * t
        return down if down > 0 else t
    if mode == "up":
        ceil_p = int(math.ceil(p))
        t = tick_size(ceil_p, table)
        return -(-ceil_p // t) * t
    if mode == "nearest":
        lo = round_to_tick(p, table, "down")
        hi = round_to_tick(p, table, "up")
        return lo if (p - lo) <= (hi - p) else hi
    raise ValueError(f"알 수 없는 반올림 방향입니다: {mode!r}")


def shift_ticks(price: int, n: int, table: Sequence[TickBand]) -> int:
    """유효 가격 price 에서 n 틱 이동한 가격 (n>0 위, n<0 아래).

    구간 경계를 넘으면 넘어간 구간의 호가단위를 쓴다. 1원 미만으로 내려가면 ValueError.
    """
    if not is_valid_price(price, table):
        raise ValueError(f"호가단위에 맞지 않는 가격입니다: {price}")
    p = price
    for _ in range(abs(n)):
        if n > 0:
            p += tick_size(p, table)
        else:
            if p - 1 <= 0:
                raise ValueError("가격이 0 이하로 내려갑니다")
            p -= tick_size(p - 1, table)
    return p


def ticks_between(lower: int, upper: int, table: Sequence[TickBand]) -> int:
    """유효 가격 lower ≤ upper 사이의 틱 수."""
    if lower > upper:
        raise ValueError("lower 는 upper 이하여야 합니다")
    n, p = 0, lower
    while p < upper:
        p = shift_ticks(p, 1, table)
        n += 1
    if p != upper:
        raise ValueError("upper 가 lower 에서 틱 단위로 닿지 않습니다")
    return n


def price_limits(prev_close: int, limit_rate: float, table: Sequence[TickBand]) -> tuple[int, int]:
    """전일 종가 기준 (하한가, 상한가). 단위: 원.

    상한가는 prev_close×(1+rate) 이하 최대 유효 가격, 하한가는 prev_close×(1-rate) 이상 최소 유효 가격.
    실제 KRX 산식(기준가격·절사 규칙)과 차이가 날 수 있는 보수적 근사다. 실데이터 연결 시 확인한다.
    """
    if prev_close <= 0:
        raise ValueError("전일 종가는 양수여야 합니다")
    upper = round_to_tick(prev_close * (1 + limit_rate), table, "down")
    lower = round_to_tick(prev_close * (1 - limit_rate), table, "up")
    return lower, upper


# ----- 벡터 연산 (대량 생성·집계용) -----


def tick_size_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """정수 가격 배열의 호가단위 배열. 모든 가격은 양수여야 한다."""
    p = np.asarray(prices, dtype=np.int64)
    if (p <= 0).any():
        raise ValueError("가격은 양수여야 합니다")
    bounds = np.array([b.below for b in table[:-1]], dtype=np.int64)
    ticks = np.array([b.tick for b in table], dtype=np.int64)
    # price < below 인 첫 구간: searchsorted(side="right")
    return ticks[np.searchsorted(bounds, p, side="right")]


def round_down_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """실수 가격 배열을 각 가격 이하 최대 유효 가격으로 내린다 (round_to_tick "down" 의 벡터판)."""
    p = np.floor(np.round(np.asarray(prices, dtype=np.float64), 6)).astype(np.int64)
    p = np.maximum(p, 1)
    t = tick_size_array(p, table)
    out = (p // t) * t
    return np.where(out > 0, out, t)
