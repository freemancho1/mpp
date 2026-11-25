"""common/: 설정 읽기, KST 시간 변환, 거래 캘린더."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from mps.common.calendar import TradingCalendar
from mps.common.config import ConfigError, load_market, load_paths, load_trading_mode, parse_hhmm
from mps.common.timeutil import KST, NaiveDatetimeError, from_epoch_ns, kst, kst_date, to_epoch_ns, to_kst


# ----- 시간 -----

def test_epoch_ns_round_trip_keeps_kst() -> None:
    value = kst(dt.date(2026, 11, 25), dt.time(9, 0))
    ns = to_epoch_ns(value)
    # 2026-11-25 09:00 KST = 00:00 UTC
    assert ns == int(dt.datetime(2026, 11, 25, tzinfo=dt.timezone.utc).timestamp()) * 1_000_000_000
    back = from_epoch_ns(ns)
    assert back == value and back.tzinfo == KST


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(NaiveDatetimeError):
        to_epoch_ns(dt.datetime(2026, 11, 25, 9, 0))
    with pytest.raises(NaiveDatetimeError):
        to_kst(dt.datetime(2026, 11, 25, 9, 0))


def test_kst_date_uses_kst_not_utc() -> None:
    # UTC 11-24 23:30 = KST 11-25 08:30
    utc_value = dt.datetime(2026, 11, 24, 23, 30, tzinfo=dt.timezone.utc)
    assert kst_date(utc_value) == dt.date(2026, 11, 25)


def test_kst_rejects_time_with_tzinfo() -> None:
    with pytest.raises(ValueError):
        kst(dt.date(2026, 11, 25), dt.time(9, 0, tzinfo=dt.timezone.utc))


# ----- 설정 -----

def test_parse_hhmm() -> None:
    assert parse_hhmm("15:30") == dt.time(15, 30)
    for bad in ("1530", "24:00", "9:60", "ab:cd"):
        with pytest.raises(ConfigError):
            parse_hhmm(bad)


def test_load_paths_uses_env_root(_isolate_data_root: Path) -> None:
    paths = load_paths()
    assert paths.data_root == _isolate_data_root.resolve()
    assert paths.db_file == paths.data_root / "db" / "mpp.sqlite3"
    assert paths.logs_dir == paths.data_root / "logs"


def test_load_paths_rejects_paths_outside_root(config_dir: Path) -> None:
    (config_dir / "paths.yaml").write_text("data_root: /tmp/x\ndb_file: ../escape.sqlite3\nlogs_dir: logs\n")
    with pytest.raises(ConfigError):
        load_paths(config_dir)


def test_trading_mode_defaults_to_paper(config_dir: Path) -> None:
    assert load_trading_mode() == "paper"   # 저장소 설정은 반드시 paper
    (config_dir / "trading_mode.yaml").write_text("{}\n")
    assert load_trading_mode(config_dir) == "paper"
    (config_dir / "trading_mode.yaml").write_text("mode: real\n")
    with pytest.raises(ConfigError):
        load_trading_mode(config_dir)


# ----- 캘린더 -----

def test_calendar_skips_weekends_and_holidays() -> None:
    calendar = TradingCalendar(load_market())
    # 2026-10-09 금 한글날, 10-10·11 주말
    assert calendar.trading_days(dt.date(2026, 10, 8), dt.date(2026, 10, 12)) == [
        dt.date(2026, 10, 8), dt.date(2026, 10, 12)]
    assert calendar.previous_trading_day(dt.date(2026, 10, 12)) == dt.date(2026, 10, 8)
    assert calendar.session_open(dt.date(2026, 10, 12)) == kst(dt.date(2026, 10, 12), dt.time(9, 0))
