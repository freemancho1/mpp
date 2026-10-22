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
        # (시각, 순서, 이벤트). 같은 시각이면 호가(0)를 체결(1)보다 먼저 낸다
        events: list[tuple[int, int, Event]] = []
        for symbol in self.symbols:
            ticks = read_day(self.tick_dir, symbol, self.day)
            book = read_day(self.book_dir, symbol, self.day)
            for book_row in book.to_dict("records"):
                events.append((int(book_row["ts"]), 0, BookEvent(symbol, int(book_row["ts"]), book_row)))
            for ts, price, qty, side in zip(ticks["ts"].to_numpy(np.int64), ticks["price"], ticks["qty"],
                                            ticks["side"]):
                events.append((int(ts), 1, TickEvent(symbol, int(ts), int(price), int(qty), int(side))))
        # 여러 종목을 시간 순으로 섞는다 (실시간에서 이벤트가 도착하는 순서와 같게)
        events.sort(key=lambda item: (item[0], item[1]))
        return [event for ts, _, event in events if self.end_ns is None or ts < self.end_ns]

    async def events(self) -> AsyncIterator[Event]:
        """이벤트를 시간 순서로 낸다. 일정 개수마다 이벤트 루프에 양보한다."""
        events = await asyncio.to_thread(self._load)
        prev_ns: int | None = None
        for index, event in enumerate(events):
            # 실제 시간 배속 재생이면 이벤트 사이 간격만큼 기다린다
            if self.speed and prev_ns is not None and event.ts_ns > prev_ns:
                await asyncio.sleep((event.ts_ns - prev_ns) / 1e9 / self.speed)
            # 최대 속도면 1000건마다 이벤트 루프에 양보한다 (다른 작업이 굶지 않게)
            elif index % 1000 == 0:
                await asyncio.sleep(0)
            prev_ns = event.ts_ns
            yield event


def frame_from_ticks(events: list[TickEvent]) -> pd.DataFrame:
    """TickEvent 목록 → 체결 DataFrame (schema 형식)."""
    return pd.DataFrame({"ts": [event.ts_ns for event in events], "symbol": [event.symbol for event in events],
                         "price": [event.price for event in events], "qty": [event.qty for event in events],
                         "side": [event.side for event in events]})
