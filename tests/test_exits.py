"""청산 규칙(거래 완료 기준) 테스트: 초기 손절·추적 손절·조임·목표가·추세 이탈·갭·상태 복구."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from mps.common.config import ExitParams, load_costs
from mps.execution.exits import ExitPlan

COSTS = load_costs()
# 일 ATR 100원 기준으로 읽기 쉬운 값
EX = ExitParams(hard_stop_atr=2.0, trail_atr=3.0, trail_min_pct=0.001, trail_max_pct=0.5, breakeven_trigger_atr=0.0,
                tighten_trigger_atr=0.0, tighten_trail_atr=0.0, target_atr=0.0, trend_exit=False)


def _plan(ex: ExitParams = EX, entry: int = 61300, atr: float = 100.0) -> ExitPlan:
    return ExitPlan.create(entry, atr, ex, COSTS)


def test_create_sets_hard_stop_on_tick_grid() -> None:
    p = _plan(atr=33.3)                       # 61300 − 66.6 = 61233.4 → 내림 61200
    assert p.stop == p.hard_stop == 61200 and p.stop_kind == "stop"
    assert p.target is None and p.highest == 61300
    assert _plan(dataclasses.replace(EX, target_atr=4.0), atr=33.3).target == 61500   # 61433.2 → 올림


def test_create_requires_daily_atr() -> None:
    for bad in (float("nan"), 0.0, -1.0):
        with pytest.raises(ValueError):
            _plan(atr=bad)


def test_trail_follows_peak_and_never_lowers() -> None:
    p = _plan()
    p.update_after_bar(62000, EX, COSTS)      # 고점 62000 − 300 = 61700 > 초기 손절 61100
    assert (p.stop, p.stop_kind) == (61700, "trail")
    p.update_after_bar(61500, EX, COSTS)      # 고점 그대로 → 손절가 유지
    assert p.stop == 61700
    p.new_day(500.0, 61000, float("nan"), EX, COSTS)   # ATR 이 커져도 손절가를 내리지 않는다
    assert p.stop == 61700


def test_trail_width_is_clamped_by_pct() -> None:
    wide = dataclasses.replace(EX, trail_atr=50.0, trail_max_pct=0.02)     # 5000원 → 고점의 2% 로 제한
    p = _plan(wide)
    p.update_after_bar(70000, wide, COSTS)
    assert p.stop == 70000 - 1400
    fixed = dataclasses.replace(EX, trail_atr=0.0, trail_min_pct=0.15, trail_max_pct=0.15)   # 고정 15%
    q = _plan(fixed)
    q.update_after_bar(80000, fixed, COSTS)
    assert q.stop == 68000


def test_breakeven_and_tighten() -> None:
    ex = dataclasses.replace(EX, breakeven_trigger_atr=1.5, tighten_trigger_atr=6.0, tighten_trail_atr=1.0)
    p = _plan(ex)
    assert p.breakeven == 61600               # 비용 후 본전 체결가 61,500 + 매도 슬리피지 1틱
    p.update_after_bar(61400, ex, COSTS)      # +100: 아직 조건 없음
    assert p.stop == 61100
    p.update_after_bar(61500, ex, COSTS)      # +200 ≥ 150 이지만 본전 61,600 이 고점 이상이라 적용하지 않는다
    assert (p.stop, p.stop_kind) == (61200, "trail")
    p.update_after_bar(61700, ex, COSTS)      # 고점 61,700 > 본전 → 본전 61,600 > 추적 61,400
    assert (p.stop, p.stop_kind) == (61600, "breakeven")
    p.update_after_bar(62300, ex, COSTS)      # +1,000 ≥ 600: 추적 배수 1 → 62,200
    assert (p.stop, p.stop_kind) == (62200, "trail")


@pytest.mark.parametrize("entry", [1_234, 4_990, 19_990, 30_000, 49_950, 61_300, 199_900, 480_000])
def test_breakeven_exit_has_no_loss_after_slippage(entry: int) -> None:
    # 본전 손절가에서 청산하면 매도 슬리피지·수수료·거래세를 다 빼도 손실이 없어야 한다
    from mps.common.costs import slipped_price
    from mps.common.ticks import round_to_tick
    from mps.features.labels import net_return

    e = round_to_tick(entry, COSTS.tick_size_table, "nearest")
    p = _plan(EX, e, 100.0)
    fill = slipped_price(p.breakeven, "sell", COSTS)
    assert net_return(e, fill, COSTS) >= 0


def test_check_bar_priorities() -> None:
    ex = dataclasses.replace(EX, target_atr=4.0)          # 목표 61700, 손절 61100
    p = _plan(ex)
    assert p.check_bar(61300, 61800, 61000, 61400) == (61100, "stop")     # 같은 분봉 둘 다 → 손절
    assert p.check_bar(60900, 61000, 60800, 60900) == (61100, "stop")     # 진입 분봉: 시가 갭 판정 안 함
    assert p.check_bar(61300, 61800, 61200, 61400) == (61700, "target")
    p.update_after_bar(61300, ex, COSTS)
    assert p.check_bar(60900, 61000, 60800, 60900) == (60900, "stop_gap")
    assert p.check_bar(61900, 62000, 61800, 61900) == (61900, "target_gap")
    assert p.check_bar(61300, 61400, 61200, 61300) is None


def test_no_time_based_exit() -> None:
    p = _plan()
    for _ in range(5000):                     # 아무리 오래 보유해도 매매 조건이 없으면 청산하지 않는다
        assert p.check_bar(61300, 61400, 61200, 61300) is None
        p.update_after_bar(61400, EX, COSTS)


def test_trend_exit_next_day_open() -> None:
    ex = dataclasses.replace(EX, trend_exit=True)
    p = _plan(ex)
    p.new_day(100.0, prev_close=61500, daily_ma=61400, ex=ex, costs=COSTS)   # 종가 ≥ 이동평균 → 유지
    assert p.pending_exit is None
    p.new_day(100.0, prev_close=61300, daily_ma=61400, ex=ex, costs=COSTS)   # 종가 < 이동평균 → 다음 시가
    assert p.check_bar(61200, 61300, 61150, 61250) == (61200, "trend_exit")
    assert p.check_price(61250) == "trend_exit"
    q = _plan()
    q.new_day(100.0, prev_close=61300, daily_ma=61400, ex=EX, costs=COSTS)   # 규칙을 끄면 무시
    assert q.pending_exit is None


def test_new_day_narrower_atr_raises_stop() -> None:
    p = _plan()
    p.update_after_bar(62000, EX, COSTS)      # 61700
    p.new_day(50.0, 62000, float("nan"), EX, COSTS)   # 추적 폭 150 → 61850 → 호가단위 내림 61800
    assert p.stop == 61800 and p.atr == 50.0
    p.new_day(float("nan"), 62000, float("nan"), EX, COSTS)   # 일 ATR 이 없으면 이전 값 유지
    assert p.atr == 50.0


def test_state_round_trip() -> None:
    p = _plan(dataclasses.replace(EX, target_atr=4.0))
    p.update_after_bar(62000, EX, COSTS)
    q = ExitPlan.from_state(p.to_state())
    assert q == p


@pytest.mark.parametrize("seed", range(20))
def test_scan_bars_matches_bar_by_bar(seed: int) -> None:
    rng = np.random.default_rng(seed)
    ex = dataclasses.replace(EX, hard_stop_atr=float(rng.uniform(1, 4)), trail_atr=float(rng.uniform(1, 5)),
                             trail_min_pct=0.002, trail_max_pct=0.05, breakeven_trigger_atr=float(rng.choice([0, 1.5])),
                             tighten_trigger_atr=float(rng.choice([0, 3])), tighten_trail_atr=1.0,
                             target_atr=float(rng.choice([0, 6])))
    n = 400
    close = np.round(61300 + np.cumsum(rng.normal(0, 40, n)) / 100) * 100
    o = np.concatenate([[61300], close[:-1]]).astype(np.int64)
    h = (np.maximum(o, close) + rng.integers(0, 3, n) * 100).astype(np.int64)
    lo = (np.minimum(o, close) - rng.integers(0, 3, n) * 100).astype(np.int64)
    c = close.astype(np.int64)

    a, b = _plan(ex), _plan(ex)
    want = None
    for t in range(n):
        r = a.check_bar(int(o[t]), int(h[t]), int(lo[t]), int(c[t]))
        if r is not None:
            want = (t, r[0], r[1])
            break
        a.update_after_bar(int(h[t]), ex, COSTS)
    got = b.scan_bars(o, h, lo, c, ex, COSTS)
    assert got == want
    if want is not None:
        assert (b.stop, b.stop_kind, b.highest) == (a.stop, a.stop_kind, a.highest)


def test_tie_between_trail_and_breakeven_has_one_reason() -> None:
    # 추적 손절가와 본전 손절가가 호가단위 내림 뒤 같은 가격이면, 분봉 반복과 scan_bars 가 같은 사유를 내야 한다
    # 진입 30,000, 일 ATR 660: 고점 30,500 → 추적 30,500 − 330 = 30,170 → 30,150 = 본전 30,150
    ex = ExitParams(hard_stop_atr=0.5, trail_atr=0.5, trail_min_pct=0.002, trail_max_pct=0.15,
                    breakeven_trigger_atr=0.3, tighten_trigger_atr=1.0, tighten_trail_atr=0.3, target_atr=0.0,
                    trend_exit=False)
    o = np.array([30000, 30200, 30400, 30300], dtype=np.int64)
    h = np.array([30250, 30300, 30500, 30300], dtype=np.int64)
    lo = np.array([30000, 30200, 30400, 30000], dtype=np.int64)
    c = np.array([30200, 30250, 30400, 30050], dtype=np.int64)
    a, b = _plan(ex, 30000, 660.0), _plan(ex, 30000, 660.0)
    want = None
    for t in range(len(o)):
        r = a.check_bar(int(o[t]), int(h[t]), int(lo[t]), int(c[t]))
        if r is not None:
            want = (t, r[0], r[1])
            break
        a.update_after_bar(int(h[t]), ex, COSTS)
    got = b.scan_bars(o, h, lo, c, ex, COSTS)
    assert want == (3, 30150, "breakeven")
    assert got == want


@pytest.mark.parametrize("seed", range(10))
def test_scan_bars_matches_bar_by_bar_on_default_exits(seed: int) -> None:
    # 기본 청산 설정(장중 폭)과 3만 원대 호가단위(50원)에서 사유까지 같아야 한다 (동점이 자주 생기는 조건)
    from mps.common.config import load_strategy

    ex = load_strategy().exits
    rng = np.random.default_rng(seed)
    for _ in range(100):
        n = 120
        close = np.round((30_000 + np.cumsum(rng.normal(0, 60, n))) / 50) * 50
        o = np.concatenate([[30_000], close[:-1]]).astype(np.int64)
        h = (np.maximum(o, close) + rng.integers(0, 2, n) * 50).astype(np.int64)
        lo = (np.minimum(o, close) - rng.integers(0, 2, n) * 50).astype(np.int64)
        c = close.astype(np.int64)
        a, b = _plan(ex, 30_000, 660.0), _plan(ex, 30_000, 660.0)
        want = None
        for t in range(n):
            r = a.check_bar(int(o[t]), int(h[t]), int(lo[t]), int(c[t]))
            if r is not None:
                want = (t, r[0], r[1])
                break
            a.update_after_bar(int(h[t]), ex, COSTS)
        assert b.scan_bars(o, h, lo, c, ex, COSTS) == want
