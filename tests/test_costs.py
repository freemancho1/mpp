"""common/costs.py: 호가단위, 가격제한, 수수료·거래세·슬리피지, 본전 손절가."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mps.common.config import ConfigError
from mps.common.costs import (
    breakeven_sell_price,
    fill_cost,
    is_valid_price,
    load_costs,
    net_return_rate,
    price_limits,
    round_down_array,
    round_to_tick,
    round_trip,
    round_up_array,
    shift_ticks,
    shift_ticks_array,
    slipped_price,
    tick_size,
    tick_size_array,
)


@pytest.fixture
def costs():
    return load_costs()


def test_tick_size_band_edges(costs) -> None:
    table = costs.tick_size_table
    assert tick_size(1_999, table) == 1
    assert tick_size(2_000, table) == 5            # 경계 가격은 위 구간
    assert tick_size(49_950, table) == 50
    assert tick_size(50_000, table) == 100
    assert tick_size(500_000, table) == 1_000
    assert list(tick_size_array(np.array([1_999, 2_000, 50_000, 500_000]), table)) == [1, 5, 100, 1_000]
    with pytest.raises(ValueError):
        tick_size(0, table)


def test_round_and_shift(costs) -> None:
    table = costs.tick_size_table
    assert round_to_tick(50_049, table, "down") == 50_000
    assert round_to_tick(50_001, table, "up") == 50_100
    assert round_to_tick(49_975, table, "nearest") == 49_950     # 같은 거리면 아래
    assert round_to_tick(49_999.9999999, table, "down") == 50_000  # 부동소수 오차(50,000 의 계산 잔여)를 정리한다
    assert shift_ticks(50_000, -1, table) == 49_950              # 경계 아래로는 아래 구간 호가단위
    assert shift_ticks(49_950, 1, table) == 50_000
    assert shift_ticks(50_000, 2, table) == 50_200
    with pytest.raises(ValueError):
        shift_ticks(50_050, 1, table)                            # 유효 가격이 아니다
    prices = np.array([1_234.5, 49_999.0, 50_001.0])
    assert list(round_down_array(prices, table)) == [1_234, 49_950, 50_000]
    assert list(round_up_array(prices, table)) == [1_235, 50_000, 50_100]
    assert list(shift_ticks_array(np.array([50_000, 49_950]), -1, table)) == [49_950, 49_900]
    assert list(shift_ticks_array(np.array([49_950]), 1, table)) == [50_000]


def test_price_limits_inside_band(costs) -> None:
    lower, upper = price_limits(70_000, costs.price_limit_rate, costs.tick_size_table)
    assert (lower, upper) == (49_000, 91_000)
    lower, upper = price_limits(12_345, costs.price_limit_rate, costs.tick_size_table)
    # 12,345×1.3 = 16,048.5 → 내림 16,040 / ×0.7 = 8,641.5 → 올림 8,650
    assert (lower, upper) == (8_650, 16_040)
    assert is_valid_price(lower, costs.tick_size_table) and is_valid_price(upper, costs.tick_size_table)


def test_fill_and_round_trip(costs) -> None:
    buy = fill_cost("buy", 50_000, 100, costs)
    assert (buy.notional, buy.commission, buy.tax, buy.cash_flow) == (5_000_000, 750, 0, -5_000_750)
    sell = fill_cost("sell", 51_000, 100, costs)
    # 수수료 765, 거래세 10,200
    assert (sell.commission, sell.tax, sell.cash_flow) == (765, 10_200, 5_100_000 - 765 - 10_200)
    trip = round_trip(50_000, 51_000, 100, costs)
    assert trip.gross_pnl == 100_000
    assert trip.net_pnl == 100_000 - 750 - 765 - 10_200
    assert trip.net_return == pytest.approx(trip.net_pnl / 5_000_000)
    # 원 미만 절사: 1주 33원이면 수수료 0.00495 → 0
    assert fill_cost("buy", 33, 1, costs).commission == 0
    assert net_return_rate(50_000, 51_000, costs) == pytest.approx(
        (51_000 * (1 - 0.00015 - 0.002) - 50_000 * 1.00015) / 50_000)


def test_slippage_is_adverse(costs) -> None:
    assert slipped_price(50_000, "buy", costs) == 50_100
    assert slipped_price(50_000, "sell", costs) == 49_950


@pytest.mark.parametrize("entry", [1_500, 4_995, 19_990, 49_950, 50_000, 123_400, 499_500, 700_000])
def test_breakeven_sell_price_never_loses(costs, entry: int) -> None:
    stop = breakeven_sell_price(entry, costs)
    fill = slipped_price(stop, "sell", costs)
    assert net_return_rate(entry, fill, costs) >= 0
    # 한 틱 낮은 손절가는 본전이 안 된다 (가장 낮은 본전 손절가)
    lower_fill = slipped_price(shift_ticks(stop, -1, costs.tick_size_table), "sell", costs)
    assert net_return_rate(entry, lower_fill, costs) < 0


def test_load_costs_rejects_bad_table(tmp_path: Path, config_dir: Path) -> None:
    text = (config_dir / "costs.yaml").read_text(encoding="utf-8")
    (config_dir / "costs.yaml").write_text(text.replace("{ below: 50000, tick: 50 }", "{ below: 50025, tick: 50 }"),
                                           encoding="utf-8")
    with pytest.raises(ConfigError):
        load_costs(config_dir)
