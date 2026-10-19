"""호가단위·가격제한·거래비용 테스트."""

from __future__ import annotations

import pytest

from mps.common.config import load_costs
from mps.common.costs import fill_cost, round_trip, round_trip_cost_rate, slipped_price
from mps.common.ticks import (
    is_valid_price,
    price_limits,
    round_to_tick,
    shift_ticks,
    tick_size,
    ticks_between,
)

COSTS = load_costs()
TABLE = COSTS.tick_size_table


@pytest.mark.parametrize(
    ("price", "tick"),
    [(1, 1), (1999, 1), (2000, 5), (4995, 5), (5000, 10), (19990, 10), (20000, 50),
     (49950, 50), (50000, 100), (199900, 100), (200000, 500), (499500, 500), (500000, 1000)],
)
def test_tick_size_boundaries(price: int, tick: int) -> None:
    assert tick_size(price, TABLE) == tick


def test_tick_size_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        tick_size(0, TABLE)


@pytest.mark.parametrize(
    ("price", "mode", "expected"),
    [
        (49990, "down", 49950),
        (49990, "up", 50000),
        (49990, "nearest", 50000),
        (49975, "nearest", 49950),   # 같은 거리면 down
        (50050, "down", 50000),
        (50050, "up", 50100),
        (61234.5, "down", 61200),
        (61234.5, "up", 61300),
        (61200, "up", 61200),        # 이미 유효하면 그대로
        (49999.99999999, "up", 50000),
        (0.4, "up", 1),
    ],
)
def test_round_to_tick(price: float, mode: str, expected: int) -> None:
    assert round_to_tick(price, TABLE, mode) == expected  # type: ignore[arg-type]
    assert is_valid_price(expected, TABLE)


def test_round_to_tick_unknown_mode() -> None:
    with pytest.raises(ValueError):
        round_to_tick(100, TABLE, "half")  # type: ignore[arg-type]


def test_shift_ticks_across_boundary() -> None:
    assert shift_ticks(49950, 1, TABLE) == 50000
    assert shift_ticks(50000, 1, TABLE) == 50100
    assert shift_ticks(50000, -1, TABLE) == 49950
    assert shift_ticks(50100, -2, TABLE) == 49950
    assert shift_ticks(61200, 0, TABLE) == 61200


def test_shift_ticks_rejects_invalid_price() -> None:
    with pytest.raises(ValueError):
        shift_ticks(61234, 1, TABLE)


def test_ticks_between() -> None:
    assert ticks_between(49900, 50200, TABLE) == 4  # 49950, 50000, 50100, 50200


def test_price_limits() -> None:
    lower, upper = price_limits(61200, 0.30, TABLE)
    assert upper == 79500   # 79,560 이하 최대 유효가 (호가단위 100)
    assert lower == 42850   # 42,840 이상 최소 유효가 (호가단위 50)
    assert is_valid_price(lower, TABLE) and is_valid_price(upper, TABLE)


def test_slipped_price_is_adverse() -> None:
    assert slipped_price(61200, "buy", COSTS) == 61300
    assert slipped_price(61200, "sell", COSTS) == 61100


def test_fill_cost_values() -> None:
    buy = fill_cost("buy", 61200, 10, COSTS)
    assert buy.notional == 612000
    assert buy.commission == 91          # 612000 × 0.00015 = 91.8 → 절사
    assert buy.tax == 0
    assert buy.cash_flow == -612091
    sell = fill_cost("sell", 61500, 10, COSTS)
    assert sell.commission == 92         # 615000 × 0.00015 = 92.25
    assert sell.tax == 1230              # 615000 × 0.002
    assert sell.cash_flow == 615000 - 92 - 1230


def test_round_trip_net_pnl() -> None:
    rt = round_trip(61200, 61500, 10, COSTS)
    assert rt.gross_pnl == 3000
    assert rt.total_cost == 91 + 92 + 1230
    assert rt.net_pnl == 3000 - 1413
    assert rt.net_return == pytest.approx(1587 / 612000)


def test_small_gain_turns_into_loss_after_costs() -> None:
    rt = round_trip(61200, 61300, 10, COSTS)   # 1틱 이익
    assert rt.gross_pnl > 0 and rt.net_pnl < 0


def test_fill_rejects_non_positive_qty() -> None:
    with pytest.raises(ValueError):
        fill_cost("buy", 61200, 0, COSTS)


def test_round_trip_cost_rate_in_expected_range() -> None:
    # README 2절: 왕복 비용 대략 0.25~0.35%
    rate = round_trip_cost_rate(61200, COSTS)
    assert 0.0025 <= rate <= 0.0060
    assert rate == pytest.approx(0.0003 + 0.002 + 200 / 61200)


def test_vector_tick_helpers_match_scalar() -> None:
    import numpy as np

    from mps.common.ticks import round_down_array, tick_size_array

    rng = np.random.default_rng(0)
    prices = np.concatenate([rng.uniform(1, 600000, 2000), [1999.0, 2000.0, 49999.99999999, 50000.0, 0.3]])
    down = round_down_array(prices, TABLE)
    assert down.tolist() == [round_to_tick(p, TABLE, "down") for p in prices]
    ints = np.maximum(prices.astype(np.int64), 1)
    assert tick_size_array(ints, TABLE).tolist() == [tick_size(int(p), TABLE) for p in ints]
