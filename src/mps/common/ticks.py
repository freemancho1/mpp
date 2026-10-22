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

# 호가단위에 맞추는 방향: 내림, 올림, 가까운 쪽
RoundMode = Literal["down", "up", "nearest"]

# 부동소수 오차(예: 49999.99999999)를 정리하는 자릿수 (1e-6원)
_PRICE_DECIMALS = 6


def tick_size(price: int, table: Sequence[TickBand]) -> int:
    """가격 price(원)에 적용되는 호가단위(원). price 는 양수여야 한다."""
    if price <= 0:
        raise ValueError(f"가격은 양수여야 합니다: {price}")
    # 표는 가격 구간 오름차순이다. price 가 구간 상한(below) 미만인 첫 구간의 호가단위를 쓴다
    for band in table:
        if band.below is None or price < band.below:
            return band.tick
    # 마지막 구간은 상한이 없어야(below=None) 모든 가격이 어느 구간엔가 들어간다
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
    clean_price = round(float(price), _PRICE_DECIMALS)
    if mode == "down":
        # 원 단위로 내린 뒤 그 가격 구간의 호가단위 배수로 내린다 (최소 1원)
        floor_price = max(int(math.floor(clean_price)), 1)
        tick = tick_size(floor_price, table)
        rounded_down = (floor_price // tick) * tick
        # 1원 미만으로 내려가면 가장 작은 유효 가격(한 틱)을 돌려준다
        return rounded_down if rounded_down > 0 else tick
    if mode == "up":
        # 원 단위로 올린 뒤 그 가격 구간의 호가단위 배수로 올린다 (-(-a // b) 는 정수 올림 나눗셈)
        ceil_price = int(math.ceil(clean_price))
        tick = tick_size(ceil_price, table)
        return -(-ceil_price // tick) * tick
    if mode == "nearest":
        # 아래·위 후보를 모두 구해 더 가까운 쪽. 같은 거리면 아래(보수적)
        below = round_to_tick(clean_price, table, "down")
        above = round_to_tick(clean_price, table, "up")
        return below if (clean_price - below) <= (above - clean_price) else above
    raise ValueError(f"알 수 없는 반올림 방향입니다: {mode!r}")


def shift_ticks(price: int, n: int, table: Sequence[TickBand]) -> int:
    """유효 가격 price 에서 n 틱 이동한 가격 (n>0 위, n<0 아래).

    구간 경계를 넘으면 넘어간 구간의 호가단위를 쓴다. 1원 미만으로 내려가면 ValueError.
    """
    if not is_valid_price(price, table):
        raise ValueError(f"호가단위에 맞지 않는 가격입니다: {price}")
    current = price
    # 한 틱씩 움직인다. 구간 경계를 넘을 때 호가단위가 바뀌므로 한 번에 n×틱 으로 계산할 수 없다
    for _ in range(abs(n)):
        if n > 0:
            # 위로: 현재 가격 구간의 호가단위만큼 올린다
            current += tick_size(current, table)
        else:
            if current - 1 <= 0:
                raise ValueError("가격이 0 이하로 내려갑니다")
            # 아래로: "바로 아래 가격"(current-1) 이 속한 구간의 호가단위만큼 내린다
            # (예: 50,000 에서 한 틱 아래는 50원 단위가 아니라 10원 단위 구간이라 49,990)
            current -= tick_size(current - 1, table)
    return current


def ticks_between(lower: int, upper: int, table: Sequence[TickBand]) -> int:
    """유효 가격 lower ≤ upper 사이의 틱 수."""
    if lower > upper:
        raise ValueError("lower 는 upper 이하여야 합니다")
    n_ticks, current = 0, lower
    # 구간마다 호가단위가 달라 나눗셈으로 구할 수 없으므로 한 틱씩 세어 올라간다
    while current < upper:
        current = shift_ticks(current, 1, table)
        n_ticks += 1
    if current != upper:
        raise ValueError("upper 가 lower 에서 틱 단위로 닿지 않습니다")
    return n_ticks


def price_limits(prev_close: int, limit_rate: float, table: Sequence[TickBand]) -> tuple[int, int]:
    """전일 종가 기준 (하한가, 상한가). 단위: 원.

    상한가는 prev_close×(1+rate) 이하 최대 유효 가격, 하한가는 prev_close×(1-rate) 이상 최소 유효 가격.
    실제 KRX 산식(기준가격·절사 규칙)과 차이가 날 수 있는 보수적 근사다. 실데이터 연결 시 확인한다.
    """
    if prev_close <= 0:
        raise ValueError("전일 종가는 양수여야 합니다")
    # 제한폭 안쪽으로 맞춘다: 상한은 내림, 하한은 올림
    upper_limit = round_to_tick(prev_close * (1 + limit_rate), table, "down")
    lower_limit = round_to_tick(prev_close * (1 - limit_rate), table, "up")
    return lower_limit, upper_limit


# ----- 벡터 연산 (대량 생성·집계용) -----


def tick_size_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """정수 가격 배열의 호가단위 배열. 모든 가격은 양수여야 한다."""
    price_array = np.asarray(prices, dtype=np.int64)
    if (price_array <= 0).any():
        raise ValueError("가격은 양수여야 합니다")
    # 구간 상한 목록(마지막 구간은 상한 없음)과 구간별 호가단위
    band_upper_bounds = np.array([band.below for band in table[:-1]], dtype=np.int64)
    band_ticks = np.array([band.tick for band in table], dtype=np.int64)
    # price < below 인 첫 구간 번호 = searchsorted(side="right"). 상한과 같은 가격은 다음 구간
    return band_ticks[np.searchsorted(band_upper_bounds, price_array, side="right")]


def round_down_array(prices: np.ndarray, table: Sequence[TickBand]) -> np.ndarray:
    """실수 가격 배열을 각 가격 이하 최대 유효 가격으로 내린다 (round_to_tick "down" 의 벡터판)."""
    # round_to_tick 과 같은 순서: 오차 정리 → 원 단위 내림 → 최소 1원
    floor_prices = np.floor(np.round(np.asarray(prices, dtype=np.float64), _PRICE_DECIMALS)).astype(np.int64)
    floor_prices = np.maximum(floor_prices, 1)
    ticks = tick_size_array(floor_prices, table)
    rounded_down = (floor_prices // ticks) * ticks
    # 0 이 되면 가장 작은 유효 가격(한 틱)
    return np.where(rounded_down > 0, rounded_down, ticks)
