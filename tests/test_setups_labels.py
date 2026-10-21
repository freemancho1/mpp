"""셋업 탐지·완료 기준 라벨 테스트 (시간 제한 없음, 여러 날 보유)."""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mps.collect.synthetic import generate, load_synthetic_config
from mps.common.calendar import TradingCalendar
from mps.common.config import ExitParams, load_costs, load_market, load_strategy
from mps.common.costs import slipped_price
from mps.common.timeutil import kst, to_epoch_ns
from mps.features.bars import build_bars, daily_summary
from mps.features.features import compute_features
from mps.features.labels import entry_cutoff_bar_idx, force_close_bar_idx, label_events, net_return
from mps.models.setups import detect_setups

CAL = TradingCalendar.from_config()
CAL_FC = TradingCalendar(load_market(), "15:15")    # 강제 청산을 쓰는 경우 (리스크 계층)
CAL_NO = TradingCalendar(load_market(), None)       # 강제 청산 없음
COSTS = load_costs()
ST = load_strategy()
ST2 = dataclasses.replace(ST, features=dataclasses.replace(ST.features, daily_atr_window=2, daily_ma_window=2))
DAY = dt.date(2026, 10, 19)
# 일 ATR 100원: 초기 손절 = 진입가 − 200, 추적 = 고점 − 300
EX = ExitParams(hard_stop_atr=2.0, trail_atr=3.0, trail_min_pct=0.001, trail_max_pct=0.5, breakeven_trigger_atr=0.0,
                tighten_trigger_atr=0.0, tighten_trail_atr=0.0, target_atr=0.0, trend_exit=False)


def _frame(opens, highs, lows, closes, day=DAY, start_idx=100, daily_atr=100.0, daily_ma=np.nan,
           prev_close=61200.0) -> pd.DataFrame:
    n = len(opens)
    o = to_epoch_ns(kst(day, dt.time(9, 0)))
    idx = np.arange(start_idx, start_idx + n)
    return pd.DataFrame({
        "symbol": "005930", "day": pd.Timestamp(day), "bar_idx": idx,
        "end_ts": o + (idx + 1) * 60_000_000_000,
        "open": opens, "high": highs, "low": lows, "close": closes, "atr": 50.0,
        "daily_atr": daily_atr, "daily_ma": daily_ma, "prev_close": prev_close,
    })


def _flat(n: int, **kw) -> pd.DataFrame:
    # 진입가 61300 (시가 61200 + 1틱), 초기 손절 61100, 고점 61300 → 추적 61000. 어떤 조건에도 닿지 않는다
    return _frame([61200] * n, [61300] * n, [61200] * n, [61200] * n, **kw)


def _event(row: int = 0) -> pd.DataFrame:
    return pd.DataFrame({"row": [row], "setup": ["test"]})


def _label(f: pd.DataFrame, ex: ExitParams = EX, cal: TradingCalendar = CAL_NO, row: int = 0) -> pd.DataFrame:
    return label_events(f, _event(row), ex, COSTS, cal)


def test_cutoff_and_force_close_bar_idx() -> None:
    assert force_close_bar_idx(CAL_FC) == 374 and entry_cutoff_bar_idx(CAL_FC) == 374  # 15:14~15:15 분봉
    assert force_close_bar_idx(CAL_NO) is None and entry_cutoff_bar_idx(CAL_NO) == 379  # 15:19~15:20 분봉


def test_hard_stop_hit() -> None:
    # 진입: 분봉1 시가 61200 + 1틱 = 61300, 초기 손절 61100
    f = _frame([61200, 61200, 61200], [61200, 61300, 61200], [61200, 61200, 61000], [61200, 61200, 61100])
    lab = _label(f).iloc[0]
    assert lab.entry_price == 61300 and lab.stop0 == 61100
    assert lab.exit_reason == "stop" and lab.exit_row == 2 and lab.exit_price == 61000   # 61100 − 1틱
    assert lab.net_ret == pytest.approx(net_return(61300, 61000, COSTS)) and lab.label == 0
    assert lab.t_end == f.end_ts.iloc[2] and lab.holding_minutes == 2 and lab.holding_days == 1


def test_trailing_stop_takes_profit() -> None:
    # 고점 62500 이후 추적 손절 62200 에 청산 → 비용 후 이익
    f = _frame([61200, 61200, 62000, 62400, 62300], [61200, 61500, 62400, 62500, 62300],
               [61200, 61200, 61900, 62300, 62100], [61200, 61400, 62300, 62400, 62200])
    lab = _label(f).iloc[0]
    assert lab.exit_reason == "trail" and lab.exit_row == 4 and lab.exit_price == 62100
    assert lab.label == 1


def test_win_label_needs_min_return() -> None:
    f = _frame([61200, 61200, 62000, 62400, 62300], [61200, 61500, 62400, 62500, 62300],
               [61200, 61200, 61900, 62300, 62100], [61200, 61400, 62300, 62400, 62200])
    r = float(_label(f).iloc[0].net_ret)
    assert r > 0
    assert label_events(f, _event(), EX, COSTS, CAL_NO, min_win_return=r - 1e-9).iloc[0].label == 1
    assert label_events(f, _event(), EX, COSTS, CAL_NO, min_win_return=r).iloc[0].label == 0  # 같으면 승리 아님


def test_both_hit_same_bar_is_stop() -> None:
    f = _frame([61200, 61200, 61200], [61200, 61300, 62000], [61200, 61200, 61000], [61200, 61200, 61400])
    assert _label(f, dataclasses.replace(EX, target_atr=4.0)).iloc[0].exit_reason == "stop"


def test_gap_through_stop_exits_at_open() -> None:
    f = _frame([61200, 61200, 60800], [61200, 61300, 60900], [61200, 61200, 60700], [61200, 61200, 60800])
    lab = _label(f).iloc[0]
    assert lab.exit_reason == "stop_gap" and lab.exit_price == 60700  # 60800 − 1틱


def test_no_time_limit_incomplete_event_is_censored() -> None:
    lab = _label(_flat(300))                  # 300분 동안 조건이 없으면 끝나지 않는다 → 데이터 끝 → 제외
    assert lab.empty and lab.attrs["n_censored"] == 1


def test_holds_across_days_until_condition() -> None:
    d1 = _flat(280, start_idx=100)            # 첫날 끝까지 조건 없음
    d2 = _frame([61200, 61200, 61200], [61300, 61300, 61200], [61150, 61150, 61000], [61200, 61200, 61000],
                day=DAY + dt.timedelta(days=1), start_idx=0)
    lab = _label(pd.concat([d1, d2], ignore_index=True)).iloc[0]
    assert lab.exit_reason == "stop" and lab.holding_days == 2
    assert lab.exit_row == 280 + 2 and lab.t_end == d2.end_ts.iloc[2]


def test_new_day_updates_daily_atr() -> None:
    # 둘째 날 일 ATR 이 50 으로 줄면 추적 폭 150: 고점 61500 → 61350 → 내림 61300 에 청산
    # (일 ATR 100 그대로면 추적 61200 이라 청산되지 않는다)
    d1 = _flat(280, start_idx=100)
    kw = dict(day=DAY + dt.timedelta(days=1), start_idx=0)
    d2 = _frame([61300, 61400], [61500, 61400], [61250, 61300], [61400, 61300], daily_atr=50.0, **kw)
    lab = _label(pd.concat([d1, d2], ignore_index=True)).iloc[0]
    assert lab.exit_reason == "trail" and lab.exit_row == 281 and lab.exit_price == 61200
    same = _frame([61300, 61400], [61500, 61400], [61250, 61300], [61400, 61300], daily_atr=100.0, **kw)
    assert _label(pd.concat([d1, same], ignore_index=True)).empty


def test_trend_exit_at_next_open() -> None:
    d1 = _flat(280, start_idx=100)
    d2 = _flat(5, day=DAY + dt.timedelta(days=1), start_idx=0, daily_ma=61500.0, prev_close=61300.0)
    lab = _label(pd.concat([d1, d2], ignore_index=True), dataclasses.replace(EX, trend_exit=True)).iloc[0]
    assert lab.exit_reason == "trend_exit" and lab.exit_row == 280 and lab.exit_price == 61100   # 시가 − 1틱


def test_force_close_when_enabled() -> None:
    f = _flat(4, start_idx=372)
    lab = _label(f, cal=CAL_FC).iloc[0]
    assert lab.exit_reason == "force_close" and f.bar_idx.iloc[lab.exit_row] == 374


def test_events_without_entry_bar_are_dropped() -> None:
    assert _label(_flat(3, start_idx=374), cal=CAL_FC).empty          # 다음 분봉이 진입 마감 이후
    assert not _label(_frame([61200, 61200, 61000], [61200, 61300, 61000], [61200, 61200, 60900],
                             [61200, 61200, 61000], start_idx=377)).empty
    assert _label(_flat(2), row=1).empty                               # 다음 분봉 없음
    assert _label(_flat(3, daily_atr=np.nan)).empty                    # 일 ATR(전일까지) 없음


def test_entry_never_crosses_day() -> None:
    a = _flat(2, start_idx=378)
    b = _flat(2, day=DAY + dt.timedelta(days=1), start_idx=0)
    assert _label(pd.concat([a, b], ignore_index=True), row=1).empty


# ----- 실제 파이프라인 위에서 -----

@pytest.fixture(scope="module")
def feats() -> pd.DataFrame:
    raw = list(generate(load_synthetic_config(n_days=8), ["005930"], COSTS, CAL))
    bars = pd.concat([build_bars(d.ticks, d.orderbook, d.symbol, d.day, CAL) for d in raw], ignore_index=True)
    daily = pd.DataFrame([daily_summary(d.ticks, d.symbol, d.day) for d in raw])
    return compute_features(bars, daily, ST2.features, 380)


# 가상 데이터 8일 안에서 대부분 완료되도록 좁힌 청산 폭
EX_TIGHT = dataclasses.replace(ST.exits, hard_stop_atr=0.5, trail_atr=0.5, trail_min_pct=0.002)


def test_setups_respect_window_and_cooldown(feats: pd.DataFrame) -> None:
    ev = detect_setups(feats, ST.setups)
    assert not ev.empty
    wall = pd.to_datetime(ev["end_ts"], utc=True).dt.tz_convert("Asia/Seoul").dt.time
    assert ((wall >= ST.setups.entry_start) & (wall <= ST.setups.entry_end)).all()
    for _, g in ev.groupby(["day", "setup"]):
        assert (np.diff(g["bar_idx"].to_numpy()) >= ST.setups.cooldown_minutes).all()


def test_setups_have_no_future_leak(feats: pd.DataFrame) -> None:
    full = detect_setups(feats, ST.setups)
    cut = int(len(feats) * 0.6)
    part = detect_setups(feats.iloc[: cut + 1], ST.setups)
    pd.testing.assert_frame_equal(full[full["row"] <= cut].reset_index(drop=True), part)


def test_label_depends_only_on_bars_up_to_exit(feats: pd.DataFrame) -> None:
    ev = detect_setups(feats, ST.setups)
    lab = label_events(feats, ev, EX_TIGHT, COSTS, CAL_NO)
    assert not lab.empty and (lab["holding_days"] > 1).any()
    for r in (lab.iloc[len(lab) // 2], lab.loc[lab["holding_days"].idxmax()]):
        f2 = feats.copy()
        after = f2.index > r.exit_row
        f2.loc[after, ["open", "high", "low", "close"]] = 99000
        f2.loc[after, ["daily_atr", "daily_ma", "prev_close"]] = 1.0
        lab2 = label_events(f2, ev[ev["row"] == r.row], EX_TIGHT, COSTS, CAL_NO)
        assert lab2.iloc[0].net_ret == r.net_ret and lab2.iloc[0].exit_row == r.exit_row


def test_label_entry_is_after_decision(feats: pd.DataFrame) -> None:
    lab = label_events(feats, detect_setups(feats, ST.setups), EX_TIGHT, COSTS, CAL_NO)
    assert (lab["entry_row"] == lab["row"] + 1).all()
    assert (lab["t_end"] > lab["end_ts"]).all()
    assert (lab["entry_price"] == [slipped_price(int(feats.at[e, "open"]), "buy", COSTS) for e in lab["entry_row"]]).all()
