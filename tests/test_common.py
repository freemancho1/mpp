"""common/: 설정 읽기, KST 시간 변환, 거래 캘린더."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from mps.common.calendar import TradingCalendar
from mps.common.config import ConfigError, load_market, load_paths, load_quote_server, load_trading_mode, parse_hhmm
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


def test_trading_mode_defaults_to_paper(tmp_path: Path) -> None:
    """TRADING_MODE 가 없거나 비어 있으면 모의다."""
    assert load_trading_mode() == "paper"                                # .env 없음
    env = tmp_path / ".env"
    env.write_text("KIS_APP_KEY=x\n", encoding="utf-8")
    assert load_trading_mode(env, environ={}) == "paper"                 # 키 없음
    env.write_text("TRADING_MODE=\n", encoding="utf-8")
    assert load_trading_mode(env, environ={}) == "paper"                 # 빈 값


def test_trading_mode_reads_env_file(tmp_path: Path) -> None:
    """.env 의 PAPER/LIVE 를 대소문자·따옴표·공백과 무관하게 읽는다."""
    env = tmp_path / ".env"
    for text, expected in (("TRADING_MODE=PAPER", "paper"), ("TRADING_MODE = live ", "live"),
                           ('TRADING_MODE="LIVE"', "live")):
        env.write_text(f"# 주석\n{text}\n", encoding="utf-8")
        assert load_trading_mode(env, environ={}) == expected


def test_trading_mode_rejects_unknown_value(tmp_path: Path) -> None:
    """알 수 없는 값은 실전으로도 모의로도 해석하지 않고 오류를 낸다."""
    env = tmp_path / ".env"
    for value in ("REAL", "1", "paper_trading"):
        env.write_text(f"TRADING_MODE={value}\n", encoding="utf-8")
        with pytest.raises(ConfigError):
            load_trading_mode(env, environ={})


def test_trading_mode_environment_overrides_env_file(tmp_path: Path) -> None:
    """비어 있지 않은 환경변수가 .env 보다 먼저다. 빈 환경변수는 무시한다."""
    env = tmp_path / ".env"
    env.write_text("TRADING_MODE=LIVE\n", encoding="utf-8")
    assert load_trading_mode(env, environ={"TRADING_MODE": "paper"}) == "paper"
    assert load_trading_mode(env, environ={"TRADING_MODE": " "}) == "live"


def test_quote_server_is_separate_from_trading_mode(tmp_path: Path) -> None:
    """QUOTE_SERVER 는 TRADING_MODE 와 따로 읽는다. 없으면 모의, 알 수 없는 값은 오류 (2026-12-08 결정)."""
    assert load_quote_server() == "paper"                                # .env 없음
    env = tmp_path / ".env"
    env.write_text("TRADING_MODE=PAPER\nQUOTE_SERVER=LIVE\n", encoding="utf-8")
    assert load_quote_server(env, environ={}) == "live"
    assert load_trading_mode(env, environ={}) == "paper"                 # 주문 서버는 그대로 모의
    assert load_quote_server(env, environ={"QUOTE_SERVER": "paper"}) == "paper"
    env.write_text("QUOTE_SERVER=REAL\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_quote_server(env, environ={})


# ----- 캘린더 -----

def test_calendar_skips_weekends_and_holidays() -> None:
    calendar = TradingCalendar(load_market())
    # 2026-10-09 금 한글날, 10-10·11 주말
    assert calendar.trading_days(dt.date(2026, 10, 8), dt.date(2026, 10, 12)) == [
        dt.date(2026, 10, 8), dt.date(2026, 10, 12)]
    assert calendar.previous_trading_day(dt.date(2026, 10, 12)) == dt.date(2026, 10, 8)
    assert calendar.session_open(dt.date(2026, 10, 12)) == kst(dt.date(2026, 10, 12), dt.time(9, 0))
