"""KST 시각·거래 캘린더 테스트."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
import yaml

from mps.common import config as cfg
from mps.common.calendar import TradingCalendar
from mps.common.timeutil import (
    KST,
    NaiveDatetimeError,
    ensure_aware,
    from_epoch_ns,
    kst,
    kst_date,
    to_epoch_ns,
    to_kst,
)

CAL = TradingCalendar.from_config()


def test_naive_datetime_rejected() -> None:
    naive = dt.datetime(2026, 10, 19, 9, 0)
    with pytest.raises(NaiveDatetimeError):
        ensure_aware(naive)
    with pytest.raises(NaiveDatetimeError):
        to_kst(naive)
    with pytest.raises(NaiveDatetimeError):
        to_epoch_ns(naive)
    with pytest.raises(NaiveDatetimeError):
        CAL.is_continuous_session(naive)


def test_kst_rejects_aware_time() -> None:
    with pytest.raises(ValueError):
        kst(dt.date(2026, 10, 19), dt.time(9, 0, tzinfo=dt.timezone.utc))


def test_utc_to_kst_conversion_and_date() -> None:
    utc = dt.datetime(2026, 10, 18, 23, 30, tzinfo=dt.timezone.utc)
    assert to_kst(utc) == kst(dt.date(2026, 10, 19), dt.time(8, 30))
    assert kst_date(utc) == dt.date(2026, 10, 19)


def test_epoch_ns_roundtrip() -> None:
    t = kst(dt.date(2026, 10, 19), dt.time(9, 0, 1, 123456))
    ns = to_epoch_ns(t)
    back = from_epoch_ns(ns)
    assert back == t and back.tzinfo == KST


def test_weekend_and_holiday_not_trading() -> None:
    assert CAL.is_trading_day(dt.date(2026, 10, 19))       # 월
    assert not CAL.is_trading_day(dt.date(2026, 10, 18))   # 일
    assert not CAL.is_trading_day(dt.date(2026, 10, 9))    # 한글날


def test_trading_days_and_neighbors() -> None:
    days = CAL.trading_days(dt.date(2026, 10, 5), dt.date(2026, 10, 12))
    assert days == [dt.date(2026, 10, d) for d in (6, 7, 8, 12)]
    assert CAL.next_trading_day(dt.date(2026, 10, 8)) == dt.date(2026, 10, 12)
    assert CAL.previous_trading_day(dt.date(2026, 10, 12)) == dt.date(2026, 10, 8)


def test_session_boundaries() -> None:
    d = dt.date(2026, 10, 19)
    cal_fc = TradingCalendar(cfg.load_market(), "15:15")
    assert not CAL.is_continuous_session(kst(d, dt.time(8, 59, 59)))
    assert CAL.is_continuous_session(kst(d, dt.time(9, 0)))
    assert CAL.is_continuous_session(kst(d, dt.time(15, 19, 59)))
    assert not CAL.is_continuous_session(kst(d, dt.time(15, 20)))
    assert cal_fc.is_before_entry_cutoff(kst(d, dt.time(15, 14, 59)))
    assert not cal_fc.is_before_entry_cutoff(kst(d, dt.time(15, 15)))
    assert cal_fc.force_close_at(d) == kst(d, dt.time(15, 15))


def test_no_force_close_moves_entry_cutoff_to_closing_auction() -> None:
    cal = TradingCalendar(cfg.load_market(), None)
    d = dt.date(2026, 10, 19)
    assert cal.force_close_at(d) is None
    assert cal.entry_cutoff_at(d) == kst(d, dt.time(15, 20))
    assert cal.is_before_entry_cutoff(kst(d, dt.time(15, 19, 59)))
    assert not cal.is_before_entry_cutoff(kst(d, dt.time(15, 20)))


def test_session_check_uses_kst_for_other_timezones() -> None:
    # UTC 00:30 = KST 09:30
    utc = dt.datetime(2026, 10, 19, 0, 30, tzinfo=dt.timezone.utc)
    assert CAL.is_continuous_session(utc)


def test_force_close_after_session_rejected() -> None:
    market = cfg.load_market()
    with pytest.raises(ValueError):
        TradingCalendar(market, "15:40")


def _edit(config_dir: Path, name: str, **changes: object) -> None:
    path = config_dir / name
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data.update(changes)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def test_market_config_validation(config_dir: Path) -> None:
    _edit(config_dir, "market.yaml", session_open="15:40")
    with pytest.raises(cfg.ConfigError):
        cfg.load_market(config_dir)


def test_bad_holiday_rejected(config_dir: Path) -> None:
    _edit(config_dir, "market.yaml", holidays=["2026-13-01"])
    with pytest.raises(cfg.ConfigError):
        cfg.load_market(config_dir)


def test_synthetic_dataset_paths_are_separate(_isolate_data_root: Path) -> None:
    real = cfg.load_paths()
    syn = cfg.load_paths(dataset=cfg.SYNTHETIC)
    root = _isolate_data_root.resolve()
    assert real.base == root and real["raw_ticks"] == root / "raw" / "ticks"
    assert syn.base == root / "synthetic"
    assert syn["raw_ticks"] == root / "synthetic" / "raw" / "ticks"
    assert all(root / "raw" not in p.parents and p != root / "raw" for p in syn.subdirs.values())


def test_unknown_dataset_rejected() -> None:
    with pytest.raises(cfg.ConfigError):
        cfg.load_paths(dataset="other")


def test_synthetic_dataset_cannot_alias_real(config_dir: Path) -> None:
    _edit(config_dir, "paths.yaml", datasets={"real": "", "synthetic": ""})
    with pytest.raises(cfg.ConfigError):
        cfg.load_paths(config_dir, dataset="synthetic")
    _edit(config_dir, "paths.yaml", datasets={"real": "", "synthetic": "../x"})
    with pytest.raises(cfg.ConfigError):
        cfg.load_paths(config_dir, dataset="synthetic")
