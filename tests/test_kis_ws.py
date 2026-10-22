"""KIS 실시간 WebSocket 수집 테스트. 실제 KIS 에 접속하지 않고 가짜 연결로 메시지를 흉내 낸다."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from mps.collect import kis_ws
from mps.collect import storage
from mps.common.timeutil import KST, from_epoch_ns

SETTINGS = kis_ws.load_realtime_settings()
DAY = dt.date(2026, 10, 22)


def _tick_fields(symbol: str = "005930", hhmmss: str = "090001", price: int = 61200, qty: int = 15,
                 side: str = "1") -> list[str]:
    f = ["0"] * 46
    f[0], f[1], f[2], f[12], f[21] = symbol, hhmmss, str(price), str(qty), side
    return f


def _book_fields(symbol: str = "005930", hhmmss: str = "090001", ask1: int = 61300, bid1: int = 61200) -> list[str]:
    f = ["0"] * 59
    f[0], f[1], f[2] = symbol, hhmmss, "0"
    for i in range(10):
        f[3 + i] = str(ask1 + 100 * i)
        f[13 + i] = str(bid1 - 100 * i)
        f[23 + i] = str(1000 + i)
        f[33 + i] = str(2000 + i)
    return f


def _frame(tr_id: str, *records: list[str]) -> str:
    return f"0|{tr_id}|{len(records):03d}|" + "^".join(x for r in records for x in r)


class FakeClock:
    def __init__(self, start: dt.datetime) -> None:
        self.now = start

    def __call__(self) -> dt.datetime:
        return self.now


class FakeWs:
    """recv 마다 시계를 step 초 앞당긴다. 메시지가 떨어지면 close_with 예외를 낸다."""

    def __init__(self, messages: list[str], clock: FakeClock, step: float = 1.0,
                 close_with: Exception | None = None) -> None:
        self.messages = list(messages)
        self.sent: list[str] = []
        self.clock = clock
        self.step = step
        self.close_with = close_with

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        self.clock.now += dt.timedelta(seconds=self.step)
        if self.messages:
            return self.messages.pop(0)
        if self.close_with is not None:
            raise self.close_with
        await asyncio.sleep(0)
        raise TimeoutError


def _collector(tmp_path: Path, clock: FakeClock, waits: list[float] | None = None) -> kis_ws.RealtimeCollector:
    async def sleep(seconds: float) -> None:
        if waits is not None:
            waits.append(seconds)

    return kis_ws.RealtimeCollector(SETTINGS, ["005930", "069500"], tmp_path / "ticks", tmp_path / "book",
                                clock=clock, sleep=sleep)


def test_parse_tick_and_side_mapping() -> None:
    frame = kis_ws.parse_data(_frame("H0STCNT0", _tick_fields(side="1"), _tick_fields(side="5", qty=3)),
                          {"H0STCNT0": 22})
    assert frame is not None and len(frame.records) == 2
    rows = [kis_ws.tick_row(r, DAY) for r in frame.records]
    assert [r["side"] for r in rows] == [1, -1] and rows[1]["qty"] == 3
    t = from_epoch_ns(rows[0]["ts"]).astimezone(KST)
    assert (t.date(), t.time()) == (DAY, dt.time(9, 0, 1))
    assert kis_ws.tick_row(_tick_fields(side="3"), DAY)["side"] == 0  # 장전


def test_parse_ignores_encrypted_json_and_unknown_tr() -> None:
    assert kis_ws.parse_data("1|H0STCNI9|001|xxxx", {"H0STCNT0": 22}) is None
    assert kis_ws.parse_data('{"header": {}}', {"H0STCNT0": 22}) is None
    assert kis_ws.parse_data(_frame("H0STXXX0", _tick_fields()), {"H0STCNT0": 22}) is None


def test_parse_rejects_inconsistent_field_count() -> None:
    with pytest.raises(ValueError):
        kis_ws.parse_data("0|H0STCNT0|003|" + "^".join(_tick_fields()), {"H0STCNT0": 22})  # 46 ÷ 3 안 나눠짐
    with pytest.raises(ValueError):
        kis_ws.parse_data("0|H0STCNT0|003|" + "^".join(_tick_fields()[:45]), {"H0STCNT0": 22})  # 15개 < 최소


def test_book_row_levels() -> None:
    row = kis_ws.book_row(_book_fields(), DAY)
    assert row["ask_px_1"] == 61300 and row["ask_px_10"] == 62200
    assert row["bid_px_1"] == 61200 and row["bid_qty_10"] == 2009
    assert kis_ws.book_row_valid(row)
    assert not kis_ws.book_row_valid(kis_ws.book_row(_book_fields(ask1=61200, bid1=61200), DAY))


def test_subscribe_message() -> None:
    m = json.loads(kis_ws.subscribe_message("APPROVAL", "H0STCNT0", "005930"))
    assert m["header"]["tr_type"] == "1" and m["body"]["input"] == {"tr_id": "H0STCNT0", "tr_key": "005930"}
    assert json.loads(kis_ws.subscribe_message("A", "H0STCNT0", "005930", subscribe=False))["header"]["tr_type"] == "2"


def test_run_saves_parts_raw_text_and_answers_pingpong(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 10, 22, 9, 0, 0, tzinfo=KST))
    ping = json.dumps({"header": {"tr_id": "PINGPONG", "datetime": "20261022090005"}})
    msgs = [
        json.dumps({"header": {"tr_id": "H0STCNT0", "tr_key": "005930"},
                    "body": {"rt_cd": "0", "msg1": "SUBSCRIBE SUCCESS"}}),
        _frame("H0STCNT0", _tick_fields(hhmmss="090001"), _tick_fields(hhmmss="090002", side="5")),
        _frame("H0STCNT0", _tick_fields(symbol="069500", hhmmss="090002", price=35000)),
        _frame("H0STASP0", _book_fields(hhmmss="090002")),
        _frame("H0STASP0", _book_fields(hhmmss="090003", ask1=0, bid1=0)),  # 빈 호가: part 에서 뺀다
        ping,
    ]
    ws = FakeWs(msgs, clock)

    @contextlib.asynccontextmanager
    async def connect(url: str) -> AsyncIterator[FakeWs]:
        yield ws

    col = _collector(tmp_path, clock)
    stats = asyncio.run(col.run(connect, "ws://fake", "APPROVAL", clock.now + dt.timedelta(seconds=10)))
    assert len(ws.sent) == 5 and ws.sent[-1] == ping  # 구독 4건 + PINGPONG 응답
    assert (stats.ticks, stats.books, stats.book_dropped) == (3, 1, 1)
    ticks = storage.read_day(tmp_path / "ticks", "005930", DAY)
    assert list(ticks["side"]) == [1, -1]
    assert len(storage.read_day(tmp_path / "ticks", "069500", DAY)) == 1
    assert len(storage.read_day(tmp_path / "book", "005930", DAY)) == 1
    raw = list(storage.day_dir(tmp_path / "book", "005930", DAY).glob("ws-*.txt"))
    assert len(raw) == 1 and len(raw[0].read_text().splitlines()) == 2  # 빈 호가도 원문에는 남는다


def test_reconnect_resubscribes_and_backs_off(tmp_path: Path) -> None:
    from websockets.exceptions import ConnectionClosedError

    clock = FakeClock(dt.datetime(2026, 10, 22, 9, 0, 0, tzinfo=KST))
    conns = [FakeWs([_frame("H0STCNT0", _tick_fields())], clock, close_with=ConnectionClosedError(None, None)),
             FakeWs([_frame("H0STCNT0", _tick_fields(hhmmss="090010"))], clock)]
    used: list[FakeWs] = []

    @contextlib.asynccontextmanager
    async def connect(url: str) -> AsyncIterator[FakeWs]:
        if not conns:
            raise OSError("no network")
        ws = conns.pop(0)
        used.append(ws)
        yield ws

    waits: list[float] = []
    col = _collector(tmp_path, clock, waits)
    stats = asyncio.run(col.run(connect, "ws://fake", "K", clock.now + dt.timedelta(seconds=8)))
    assert stats.reconnects == 1 and waits == [SETTINGS.reconnect_base_seconds]
    assert all(len(w.sent) == 4 for w in used)  # 다시 접속하면 구독을 다시 보낸다
    assert stats.ticks == 2
    assert len(storage.read_day(tmp_path / "ticks", "005930", DAY)) == 2


def test_bad_record_kept_in_raw_but_not_parsed(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 10, 22, 9, 0, 0, tzinfo=KST))
    bad = _tick_fields()
    bad[2] = ""  # 가격 없음
    ws = FakeWs([_frame("H0STCNT0", bad)], clock)

    @contextlib.asynccontextmanager
    async def connect(url: str) -> AsyncIterator[FakeWs]:
        yield ws

    stats = asyncio.run(_collector(tmp_path, clock).run(connect, "u", "K", clock.now + dt.timedelta(seconds=3)))
    assert stats.bad_records == 1 and stats.ticks == 0
    assert list(storage.day_dir(tmp_path / "ticks", "005930", DAY).glob("ws-*.txt"))


def test_idle_connection_is_dropped_and_resubscribed(tmp_path: Path) -> None:
    clock = FakeClock(dt.datetime(2026, 10, 22, 9, 0, 0, tzinfo=KST))
    silent = FakeWs([_frame("H0STCNT0", _tick_fields())], clock, step=5.0)  # 첫 메시지 뒤 아무것도 안 옴
    alive = FakeWs([_frame("H0STCNT0", _tick_fields(hhmmss="090300"))], clock, step=5.0)
    conns = [silent, alive]
    used: list[FakeWs] = []

    @contextlib.asynccontextmanager
    async def connect(url: str) -> AsyncIterator[FakeWs]:
        ws = conns.pop(0) if conns else FakeWs([], clock, step=5.0)
        used.append(ws)
        yield ws

    waits: list[float] = []
    stop = clock.now + dt.timedelta(seconds=SETTINGS.idle_reconnect_seconds + 30)
    stats = asyncio.run(_collector(tmp_path, clock, waits).run(connect, "u", "K", stop))
    assert stats.reconnects >= 1 and used[1] is alive and len(alive.sent) == 4
    assert stats.ticks == 2
