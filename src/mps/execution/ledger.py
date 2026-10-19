"""거래 원장 (SQLite). 신호·주문·체결·거래(왕복) 기록.

시각은 KST ISO 문자열(+09:00)과 epoch ns 를 함께 저장한다. 이 모듈은 블로킹 I/O 이므로
실시간 엔진에서는 asyncio.to_thread 로 부른다.
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

from mps.common.timeutil import to_epoch_ns, to_kst
from mps.execution.orders import Execution, Order

_SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, ts_ns INTEGER NOT NULL, symbol TEXT NOT NULL, setup TEXT NOT NULL,
    p_win REAL, exp_ret REAL, approved INTEGER NOT NULL, reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY, created TEXT NOT NULL, updated TEXT NOT NULL, symbol TEXT NOT NULL,
    side TEXT NOT NULL, qty INTEGER NOT NULL, order_type TEXT NOT NULL, limit_price INTEGER,
    status TEXT NOT NULL, filled_qty INTEGER NOT NULL, avg_price REAL NOT NULL, tag TEXT, reject_reason TEXT
);
CREATE TABLE IF NOT EXISTS executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL, ts TEXT NOT NULL, ts_ns INTEGER NOT NULL,
    price INTEGER NOT NULL, qty INTEGER NOT NULL, commission INTEGER NOT NULL, tax INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, setup TEXT,
    entry_ts TEXT NOT NULL, exit_ts TEXT NOT NULL, qty INTEGER NOT NULL,
    entry_price REAL NOT NULL, exit_price REAL NOT NULL, net_pnl INTEGER NOT NULL, exit_reason TEXT NOT NULL
);
"""


def _iso(t: dt.datetime) -> str:
    return to_kst(t).isoformat()


class Ledger:
    """SQLite 원장. 입력: path (파일 경로, 상위 폴더는 만든다). ':memory:' 도 된다."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript(_SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def record_signal(self, ts: dt.datetime, symbol: str, setup: str, p_win: float | None,
                      exp_ret: float | None, approved: bool, reason: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO signals (ts, ts_ns, symbol, setup, p_win, exp_ret, approved, reason)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (_iso(ts), to_epoch_ns(ts), symbol, setup, p_win, exp_ret, int(approved), reason))

    def record_order(self, order: Order) -> None:
        """주문 현재 상태를 저장한다 (같은 주문 ID 는 갱신)."""
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (order.order_id, _iso(order.created_at), _iso(order.updated_at or order.created_at),
                 order.symbol, order.side, order.qty, order.order_type, order.limit_price, order.status.value,
                 order.filled_qty, order.avg_price, order.tag, order.reject_reason))

    def record_execution(self, order_id: str, exe: Execution) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO executions (order_id, ts, ts_ns, price, qty, commission, tax) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (order_id, _iso(exe.ts), to_epoch_ns(exe.ts), exe.price, exe.qty, exe.commission, exe.tax))

    def record_trade(self, symbol: str, setup: str, entry_ts: dt.datetime, exit_ts: dt.datetime, qty: int,
                     entry_price: float, exit_price: float, net_pnl: int, exit_reason: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO trades (symbol, setup, entry_ts, exit_ts, qty, entry_price, exit_price, net_pnl,"
                " exit_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (symbol, setup, _iso(entry_ts), _iso(exit_ts), qty, entry_price, exit_price, net_pnl, exit_reason))

    def query(self, sql: str, params: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
        """읽기 전용 조회 도우미."""
        return list(self.conn.execute(sql, params))
