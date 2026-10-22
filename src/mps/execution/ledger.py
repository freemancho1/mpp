"""거래 원장 (SQLite). 신호·주문·체결·거래(왕복)·이월 포지션 상태 기록.

이월 포지션 상태(carry): 장 마감 때 보유 중인 포지션의 청산 계획(ExitPlan 상태)과 진입 정보를 저장한다.
다음 거래일 엔진(또는 재시작한 엔진)이 load_carry 로 복구한다. 같은 거래일·종목은 마지막 저장값이 이긴다.

시각은 KST ISO 문자열(+09:00)과 epoch ns 를 함께 저장한다. 이 모듈은 블로킹 I/O 이므로
실시간 엔진에서는 asyncio.to_thread 로 부른다.
"""

from __future__ import annotations

import datetime as dt
import json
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
CREATE TABLE IF NOT EXISTS carry (
    day TEXT NOT NULL, symbol TEXT NOT NULL, plan TEXT, entry TEXT, realized_mark INTEGER NOT NULL,
    PRIMARY KEY (day, symbol)
);
"""

_DT_KEYS = ("entry_ts",)  # 진입 정보 중 datetime 으로 되돌릴 키


def _iso(t: dt.datetime) -> str:
    return to_kst(t).isoformat()


def _iso_default(v: object) -> object:
    if isinstance(v, dt.datetime):
        return _iso(v)
    raise TypeError(f"JSON 으로 저장할 수 없는 값입니다: {v!r}")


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
                "INSERT INTO executions (order_id, ts, ts_ns, price, qty, commission, tax)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (order_id, _iso(exe.ts), to_epoch_ns(exe.ts), exe.price, exe.qty, exe.commission, exe.tax))

    def record_trade(self, symbol: str, setup: str, entry_ts: dt.datetime, exit_ts: dt.datetime, qty: int,
                     entry_price: float, exit_price: float, net_pnl: int, exit_reason: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO trades (symbol, setup, entry_ts, exit_ts, qty, entry_price, exit_price, net_pnl,"
                " exit_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (symbol, setup, _iso(entry_ts), _iso(exit_ts), qty, entry_price, exit_price, net_pnl, exit_reason))

    def save_carry(self, day: dt.date, symbols: list[str], carry: dict[str, dict[str, object]]) -> None:
        """day 장 마감 기준 이월 상태를 저장한다. carry 에 없는 종목은 보유 없음으로 기록한다.

        입력: day, symbols (엔진이 다룬 종목), carry (종목 → {"plan": ExitPlan 상태 dict, "entry": dict,
              "realized_mark": int})
        """
        with self.conn:
            for symbol in symbols:
                carried = carry.get(symbol)
                # 보유가 없으면 plan/entry 를 NULL 로 남겨 "그날 마감 기준 보유 없음" 을 기록한다
                plan = json.dumps(carried["plan"]) if carried else None
                entry = json.dumps(carried["entry"], default=_iso_default, ensure_ascii=False) if carried else None
                realized_mark = int(carried["realized_mark"]) if carried else 0  # type: ignore[call-overload]
                # 같은 날을 다시 저장하면 그 날 줄만 바꾼다 (재실행 대비)
                self.conn.execute("INSERT OR REPLACE INTO carry VALUES (?, ?, ?, ?, ?)",
                                  (day.isoformat(), symbol, plan, entry, realized_mark))

    def load_carry(self, before: dt.date | None = None) -> tuple[dt.date | None, dict[str, dict[str, object]]]:
        """가장 최근(before 가 있으면 그 날 이전) 장 마감 기준 이월 상태. 출력: (기준일 또는 None, 종목 → 상태)."""
        # 가장 최근 기준일 (before 가 있으면 그 날보다 앞선 날 중에서)
        query = "SELECT MAX(day) FROM carry" + (" WHERE day < ?" if before else "")
        row = self.conn.execute(query, (before.isoformat(),) if before else ()).fetchone()
        if row is None or row[0] is None:
            return None, {}
        day = dt.date.fromisoformat(row[0])
        carry: dict[str, dict[str, object]] = {}
        for symbol, plan, entry, realized_mark in self.conn.execute(
                "SELECT symbol, plan, entry, realized_mark FROM carry WHERE day = ?", (row[0],)):
            if plan is None:   # 그날 마감에 보유 없음
                continue
            entry_info = json.loads(entry)
            # JSON 에 문자열로 저장한 시각을 aware datetime 으로 되돌린다
            for key in _DT_KEYS:
                if isinstance(entry_info.get(key), str):
                    entry_info[key] = dt.datetime.fromisoformat(entry_info[key])
            carry[symbol] = {"plan": json.loads(plan), "entry": entry_info, "realized_mark": int(realized_mark)}
        return day, carry

    def query(self, sql: str, params: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
        """읽기 전용 조회 도우미."""
        return list(self.conn.execute(sql, params))
