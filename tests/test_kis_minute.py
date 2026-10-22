"""KIS 1분봉 백필 테스트. 2026-10-21 모의 서버에서 받은 실제 응답(tests/fixtures/kis)을 가짜 서버로 돌려준다."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from mps.collect import kis_minute
from mps.collect import storage
from mps.collect.schema import SchemaError, validate_minutes
from mps.common.timeutil import KST, from_epoch_ns, kst
from tests.test_kis_rest import FakeTime, _client, _token_response

FIXTURES = Path(__file__).parent / "fixtures" / "kis"
DAY = dt.date(2026, 10, 20)
SETTINGS = kis_minute.load_backfill_settings()


def _fixture_rows() -> list[dict[str, Any]]:
    data = json.loads((FIXTURES / "minute_005930_20261020.json").read_text(encoding="utf-8"))
    return [r for page in data["pages"].values() for r in page]


DAY_ROWS = _fixture_rows()


class FakeKis:
    """일별 분봉·일봉 조회를 흉내 낸다. minute[(종목, YYYYMMDD)] = 그날 행 목록."""

    def __init__(self, minute: dict[tuple[str, str], list[dict[str, Any]]] | None = None,
                 daily: list[str] | None = None) -> None:
        self.minute = minute if minute is not None else {("005930", "20261020"): DAY_ROWS}
        self.daily = daily or []
        self.minute_calls: list[tuple[str, str, str]] = []
        self.fail: dict[tuple[str, str], httpx.Response] = {}

    def _minute(self, p: httpx.QueryParams) -> httpx.Response:
        sym, ymd, hour = p["FID_INPUT_ISCD"], p["FID_INPUT_DATE_1"], p["FID_INPUT_HOUR_1"]
        self.minute_calls.append((sym, ymd, hour))
        if (sym, ymd) in self.fail:
            return self.fail[(sym, ymd)]
        rows = self.minute.get((sym, ymd))
        if rows is None:  # 휴장일·없는 날: KIS 는 직전 거래일 행을 준다. 여기서는 다른 날짜 행으로 흉내 낸다
            rows = [dict(r, stck_bsop_date="20261016") for r in DAY_ROWS] if ymd == "20261018" else []
        page = sorted((r for r in rows if r["stck_cntg_hour"] <= hour), key=lambda r: r["stck_cntg_hour"],
                      reverse=True)[:kis_minute.MINUTE_PAGE_SIZE]
        return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "MCA00000", "msg1": "정상처리 되었습니다.",
                                         "output1": {}, "output2": page})

    def _daily(self, p: httpx.QueryParams) -> httpx.Response:
        lo, hi = p["FID_INPUT_DATE_1"], p["FID_INPUT_DATE_2"]
        rows = sorted((d for d in self.daily if lo <= d <= hi), reverse=True)[:kis_minute.DAILY_PAGE_SIZE]
        return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "MCA00000", "msg1": "",
                                         "output2": [{"stck_bsop_date": d} for d in rows]})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        if request.url.path == kis_minute.MINUTE_PATH:
            return self._minute(request.url.params)
        if request.url.path == kis_minute.DAILY_PATH:
            return self._daily(request.url.params)
        raise AssertionError(request.url.path)


# ----- 응답 해석 -----

def test_parse_real_day_has_regular_session_bars() -> None:
    df = kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    assert len(df) == 381
    times = [from_epoch_ns(t).astimezone(KST).time() for t in df["ts"]]
    assert times[0] == dt.time(9, 0) and times[-2] == dt.time(15, 19) and times[-1] == dt.time(15, 30)
    assert df["ts"].is_monotonic_increasing
    assert df["ts"].iloc[0] == pd.Timestamp("2026-10-20 09:00", tz="Asia/Seoul").value
    assert (df["symbol"] == "005930").all()


def test_parse_drops_other_dates_and_outside_session() -> None:
    other = dict(DAY_ROWS[0], stck_bsop_date="20261019", stck_cntg_hour="195900")
    late = dict(DAY_ROWS[0], stck_cntg_hour="180000")
    df = kis_minute.parse_minute_rows([*DAY_ROWS, other, late, DAY_ROWS[0]], "005930", DAY,
                              SETTINGS.session_start, SETTINGS.session_end)
    assert len(df) == 381  # 다른 날짜·장후·중복 행은 빠진다


def test_parse_empty() -> None:
    df = kis_minute.parse_minute_rows([], "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    assert df.empty and list(df.columns) == list(validate_minutes(df).columns)


def test_validate_minutes_rejects_bad_bars() -> None:
    df = kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    bad = df.copy()
    bad.loc[0, "high"] = bad.loc[0, "low"] - 1
    with pytest.raises(SchemaError):
        validate_minutes(bad)
    dup = pd.concat([df.iloc[:2], df.iloc[:1]]).sort_values("ts", kind="stable")
    with pytest.raises(SchemaError):
        validate_minutes(dup)


# ----- 하루치 조회 -----

def test_fetch_day_pages_backward_in_four_calls(tmp_path: Path) -> None:
    fake = FakeKis()
    client = _client(tmp_path, fake)
    df = kis_minute.fetch_minute_day(client, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    assert len(df) == 381
    assert [h for _, _, h in fake.minute_calls] == ["153000", "132000", "112000", "092000"]
    expected = kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    pd.testing.assert_frame_equal(df, expected)


def test_fetch_holiday_returns_empty_not_previous_day(tmp_path: Path) -> None:
    fake = FakeKis()
    df = kis_minute.fetch_minute_day(_client(tmp_path, fake), "005930", dt.date(2026, 10, 18),
                             SETTINGS.session_start, SETTINGS.session_end)
    assert df.empty
    assert len(fake.minute_calls) == 1


def test_fetch_stops_when_server_makes_no_progress(tmp_path: Path) -> None:
    page = sorted(DAY_ROWS, key=lambda r: r["stck_cntg_hour"], reverse=True)[:120]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "", "msg1": "", "output2": page})

    client = _client(tmp_path, handler)
    df = kis_minute.fetch_minute_day(client, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    assert len(df) == 120
    assert client.calls <= 3  # 토큰 1 + 같은 페이지 2번에서 멈춘다


def test_fetch_trading_days_pages_daily(tmp_path: Path) -> None:
    data = json.loads((FIXTURES / "daily_dates_005930.json").read_text(encoding="utf-8"))
    real = [r["stck_bsop_date"] for r in data["rows"]]
    # 100행 넘는 경우를 보려고 2026년 1~7월 평일을 덧붙인다
    extra = [d.strftime("%Y%m%d") for d in pd.bdate_range("2026-01-02", "2026-07-31").date]
    fake = FakeKis(daily=sorted(set(real + extra)))
    days = kis_minute.fetch_trading_days(_client(tmp_path, fake), "005930", dt.date(2026, 1, 1), dt.date(2026, 10, 21))
    assert days == sorted(dt.datetime.strptime(d, "%Y%m%d").date() for d in set(real + extra))
    assert dt.date(2026, 10, 9) not in days  # 한글날 (실제 응답에 없음)
    assert days[-1] == dt.date(2026, 10, 21)


# ----- 계획 -----

def test_plan_is_oldest_first_and_skips_done(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    d1, d2, d3 = dt.date(2025, 10, 22), dt.date(2025, 10, 23), dt.date(2025, 10, 24)
    df = kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)
    storage.append_date_part(df, base, d2)
    plan = kis_minute.plan_backfill(["005930", "000660"], [d3, d1, d2], base, skip={("000660", d1)})
    assert plan == [(d1, "005930"), (d2, "000660"), (d3, "005930"), (d3, "000660")]


def test_blackout_and_last_complete_day_use_kst() -> None:
    wed = dt.date(2026, 10, 21)
    assert kis_minute.in_blackout(kst(wed, dt.time(9, 0)), SETTINGS)
    assert kis_minute.in_blackout(kst(wed, dt.time(8, 30)), SETTINGS)
    assert not kis_minute.in_blackout(kst(wed, dt.time(15, 40)), SETTINGS)
    assert not kis_minute.in_blackout(kst(wed, dt.time(8, 29)), SETTINGS)
    assert not kis_minute.in_blackout(kst(dt.date(2026, 10, 24), dt.time(10, 0)), SETTINGS)  # 토요일
    # UTC 로 들어와도 KST 로 바꿔 판단한다 (00:30 UTC = 09:30 KST)
    assert kis_minute.in_blackout(dt.datetime(2026, 10, 21, 0, 30, tzinfo=dt.timezone.utc), SETTINGS)
    assert kis_minute.last_complete_day(kst(wed, dt.time(15, 39)), SETTINGS) == dt.date(2026, 10, 20)
    assert kis_minute.last_complete_day(kst(wed, dt.time(16, 0)), SETTINGS) == wed


# ----- 실행 -----

def _evening() -> dt.datetime:
    return kst(dt.date(2026, 10, 21), dt.time(18, 0))


def test_run_saves_logs_empty_and_resumes(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    empty = kis_minute.EmptyResultLog(base)
    fake = FakeKis()
    client = _client(tmp_path, fake)
    days = [dt.date(2026, 10, 19), DAY]  # 19일은 가짜 서버에 데이터가 없다
    tasks = kis_minute.plan_backfill(["005930"], days, base, empty.load())
    res = kis_minute.run_backfill(client, tasks, base, SETTINGS, empty, now=_evening)
    assert (res.saved, res.empty, res.errors, res.stopped) == (1, 1, 0, "done")
    assert len(storage.read_date(base, DAY, ["005930"])) == 381
    assert [p.name for p in storage.date_dir(base, DAY).iterdir()] == ["part-00000.parquet"]
    assert empty.load() == {("005930", dt.date(2026, 10, 19))}
    # 다시 계획하면 할 일이 없다
    assert kis_minute.plan_backfill(["005930"], days, base, empty.load()) == []


def test_run_stops_on_rate_limit_and_keeps_completed(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    fake = FakeKis(minute={("005930", "20261020"): DAY_ROWS, ("000660", "20261020"): DAY_ROWS})
    fake.fail[("000660", "20261020")] = httpx.Response(
        500, json={"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수를 초과하였습니다."})
    client = _client(tmp_path, fake, max_retries=1)
    tasks = [(DAY, "005930"), (DAY, "000660")]
    res = kis_minute.run_backfill(client, tasks, base, SETTINGS, kis_minute.EmptyResultLog(base), now=_evening)
    assert res.stopped == "rate_limit" and res.saved == 1
    assert storage.date_symbols(base, DAY) == {"005930"}  # 멈춰도 다 받은 종목은 저장된다
    assert kis_minute.plan_backfill(["005930", "000660"], [DAY], base) == [(DAY, "000660")]


def test_run_stops_in_blackout(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    fake = FakeKis()
    res = kis_minute.run_backfill(_client(tmp_path, fake), [(DAY, "005930")], base, SETTINGS, kis_minute.EmptyResultLog(base),
                          now=lambda: kst(dt.date(2026, 10, 21), dt.time(10, 0)))
    assert res.stopped == "blackout" and fake.minute_calls == []


def test_run_stops_after_consecutive_errors(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    bad = httpx.Response(200, json={"rt_cd": "1", "msg_cd": "OPSQ0002", "msg1": "없는 종목"})
    syms = [f"{i:06d}" for i in range(30)]
    fake = FakeKis(minute={})
    for s in syms:
        fake.fail[(s, "20261020")] = bad
    res = kis_minute.run_backfill(_client(tmp_path, fake), [(DAY, s) for s in syms], base, SETTINGS,
                          kis_minute.EmptyResultLog(base), now=_evening)
    assert res.stopped == "errors" and res.errors == SETTINGS.max_consecutive_errors
    assert kis_minute.EmptyResultLog(base).load() == set()  # 오류는 빈 결과로 기록하지 않는다 (다음에 다시 시도)


def test_run_stops_on_network_failure(tmp_path: Path) -> None:
    base = tmp_path / "minute"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        raise httpx.ConnectError("tethering dropped")

    res = kis_minute.run_backfill(_client(tmp_path, handler, FakeTime(), max_retries=1), [(DAY, "005930")], base,
                          SETTINGS, kis_minute.EmptyResultLog(base), now=_evening)
    assert res.stopped == "network" and res.saved == 0
    assert storage.list_dates(base) == []


# ----- 저장소 원자성 -----

def test_failed_write_leaves_no_part_or_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "minute"
    df = kis_minute.parse_minute_rows(DAY_ROWS, "005930", DAY, SETTINGS.session_start, SETTINGS.session_end)

    def boom(src: object, dst: object) -> None:
        raise OSError("disconnected")

    monkeypatch.setattr(storage.os, "link", boom)
    with pytest.raises(OSError):
        storage.append_part(df, base, "005930", DAY)
    folder = storage.day_dir(base, "005930", DAY)
    assert list(folder.iterdir()) == []
    assert not storage.has_day(base, "005930", DAY)


def test_calendar_symbol_first_and_dead_day_skipped(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    empty = kis_minute.EmptyResultLog(base)
    old = dt.date(2025, 10, 10)  # 기준 종목도 비는 날 = 조회 범위 밖
    syms = kis_minute.order_symbols(["000660", "005930", "035420"], SETTINGS.calendar_symbol)
    assert syms == ["005930", "000660", "035420"]
    fake = FakeKis(minute={("005930", "20261020"): DAY_ROWS, ("000660", "20261020"): DAY_ROWS,
                           ("035420", "20261020"): DAY_ROWS})
    tasks = kis_minute.plan_backfill(syms, [old, DAY], base, empty.load(), SETTINGS.calendar_symbol)
    res = kis_minute.run_backfill(_client(tmp_path, fake), tasks, base, SETTINGS, empty, now=_evening)
    assert (res.saved, res.empty) == (3, 1)
    assert [c[:2] for c in fake.minute_calls if c[1] == "20251010"] == [("005930", "20251010")]
    # 다음 실행 계획에서도 그 날짜는 통째로 빠진다
    assert kis_minute.plan_backfill(syms, [old, DAY], base, empty.load(), SETTINGS.calendar_symbol) == []


def test_symbols_batched_into_parts_and_resume(tmp_path: Path) -> None:
    import dataclasses

    base = tmp_path / "minute"
    syms = [f"{i:06d}" for i in range(7)]
    fake = FakeKis(minute={(s, "20261020"): DAY_ROWS for s in syms})
    settings = dataclasses.replace(SETTINGS, batch_symbols=3)
    tasks = kis_minute.plan_backfill(syms, [DAY], base)
    res = kis_minute.run_backfill(_client(tmp_path, fake), tasks[:5], base, settings, kis_minute.EmptyResultLog(base), now=_evening)
    assert res.saved == 5
    parts = sorted(p.name for p in storage.date_dir(base, DAY).iterdir())
    assert parts == ["part-00000.parquet", "part-00001.parquet"]  # 3종목 + 멈출 때 남은 2종목
    assert kis_minute.plan_backfill(syms, [DAY], base) == [(DAY, "000005"), (DAY, "000006")]
    df = storage.read_date(base, DAY)
    assert df.groupby("symbol").size().tolist() == [381] * 5
    assert len(storage.read_date(base, DAY, ["000001"])) == 381


def test_batch_flushed_when_day_changes(tmp_path: Path) -> None:
    base = tmp_path / "minute"
    d0 = dt.date(2026, 10, 19)
    rows19 = [dict(r, stck_bsop_date="20261019") for r in DAY_ROWS]
    fake = FakeKis(minute={("005930", "20261019"): rows19, ("005930", "20261020"): DAY_ROWS})
    tasks = kis_minute.plan_backfill(["005930"], [d0, DAY], base)
    kis_minute.run_backfill(_client(tmp_path, fake), tasks, base, SETTINGS, kis_minute.EmptyResultLog(base), now=_evening)
    assert storage.list_dates(base) == [d0, DAY]
    first = storage.read_date(base, d0)
    assert from_epoch_ns(int(first["ts"].iloc[0])).astimezone(KST).date() == d0


def test_seconds_until_blackout_end() -> None:
    wed = dt.date(2026, 10, 21)
    assert kis_minute.seconds_until_blackout_end(kst(wed, dt.time(15, 0)), SETTINGS) == 40 * 60
    assert kis_minute.seconds_until_blackout_end(kst(wed, dt.time(16, 0)), SETTINGS) == 0
    assert kis_minute.seconds_until_blackout_end(kst(dt.date(2026, 10, 24), dt.time(10, 0)), SETTINGS) == 0  # 토요일
