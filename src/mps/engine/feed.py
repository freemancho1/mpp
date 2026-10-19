"""시세 피드. 엔진은 체결(TickEvent)·호가(BookEvent) 이벤트를 시간 순서로 받는다.

ReplayFeed 는 raw 저장소의 하루치 데이터를 실시간처럼 흘려보낸다. KIS WebSocket 피드도 같은 이벤트를 내도록 만든다.
같은 시각이면 호가 → 체결 순서로 낸다.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mps.collect.storage import read_day


@dataclass(frozen=True)
class TickEvent:
    """체결 1건. price 원, qty 주, side +1/-1/0, ts_ns epoch ns."""

    symbol: str
    ts_ns: int
    price: int
    qty: int
    side: int


@dataclass(frozen=True)
class BookEvent:
    """호가 스냅샷 1건. row 는 mps.collect.schema.ORDERBOOK_COLUMNS 형식 dict."""

    symbol: str
    ts_ns: int
    row: dict[str, object]


Event = TickEvent | BookEvent


class ReplayFeed:
    """저장된 하루치 체결·호가 리플레이.

    입력: tick_dir, book_dir (raw 저장소), symbols, day, speed (None 이면 대기 없이 최대 속도, 1.0 이면 실제 시간),
          end_ns (이 시각 미만 이벤트만 낸다. None 이면 전부)
    """

    def __init__(self, tick_dir: Path, book_dir: Path, symbols: list[str], day: dt.date,
                 speed: float | None = None, end_ns: int | None = None) -> None:
        self.tick_dir, self.book_dir = tick_dir, book_dir
        self.symbols, self.day, self.speed, self.end_ns = symbols, day, speed, end_ns

    def _load(self) -> list[Event]:
        events: list[tuple[int, int, Event]] = []
        for s in self.symbols:
            ticks = read_day(self.tick_dir, s, self.day)
            book = read_day(self.book_dir, s, self.day)
            for r in book.to_dict("records"):
                events.append((int(r["ts"]), 0, BookEvent(s, int(r["ts"]), r)))
            for ts, p, q, sd in zip(ticks["ts"].to_numpy(np.int64), ticks["price"], ticks["qty"], ticks["side"]):
                events.append((int(ts), 1, TickEvent(s, int(ts), int(p), int(q), int(sd))))
        events.sort(key=lambda x: (x[0], x[1]))
        return [e for ts, _, e in events if self.end_ns is None or ts < self.end_ns]

    async def events(self) -> AsyncIterator[Event]:
        """이벤트를 시간 순서로 낸다. 일정 개수마다 이벤트 루프에 양보한다."""
        evs = await asyncio.to_thread(self._load)
        prev_ns: int | None = None
        for k, ev in enumerate(evs):
            if self.speed and prev_ns is not None and ev.ts_ns > prev_ns:
                await asyncio.sleep((ev.ts_ns - prev_ns) / 1e9 / self.speed)
            elif k % 1000 == 0:
                await asyncio.sleep(0)
            prev_ns = ev.ts_ns
            yield ev


def frame_from_ticks(events: list[TickEvent]) -> pd.DataFrame:
    """TickEvent 목록 → 체결 DataFrame (schema 형식)."""
    return pd.DataFrame({"ts": [e.ts_ns for e in events], "symbol": [e.symbol for e in events],
                         "price": [e.price for e in events], "qty": [e.qty for e in events],
                         "side": [e.side for e in events]})
