"""KIS 실시간 WebSocket 수집 (체결 H0STCNT0, 호가 H0STASP0).

- 받은 메시지 원문을 바로 텍스트 파일에 추가하고(필드 해석이 틀려도 다시 만들 수 있게),
  해석한 레코드는 flush_seconds 마다 raw/ticks, raw/orderbook 에 종목·일자 part 로 추가한다
- 원문: <raw/ticks|raw/orderbook>/<종목>/<날짜>/ws-<시작 HHMMSS>-<pid>.txt (실행마다 새 파일, 추가만)
- 끊기면 지수 백오프로 다시 접속하고 같은 구독을 다시 보낸다. PINGPONG 은 그대로 돌려보낸다
- idle_reconnect_seconds 동안 아무 메시지도 없으면 죽은 연결로 보고 다시 접속한다 (테더링 경로 변경 등으로
  소켓은 열린 채 데이터만 끊기는 경우)
- 단일 프로세스 비동기. 파일 쓰기는 asyncio.to_thread 로 이벤트 루프 밖에서 한다
- 필드 순서는 KIS 문서 기준이다. 모의 서버 첫 수집에서 원문과 대조해 확인한다

시각: KIS 는 HHMMSS 만 준다. 받은 날(KST)과 합쳐 ts(epoch ns)를 만든다
체결 주도 방향: CCLD_DVSN "1" 매수 → +1, "5" 매도 → −1, 그 밖(장전 등) → 0
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TextIO

import pandas as pd
from websockets.exceptions import WebSocketException

from mps.collect import storage
from mps.collect.schema import BOOK_LEVELS, SchemaError, validate_orderbook, validate_ticks
from mps.common.config import ConfigError, parse_hhmm, read_config
from mps.common.timeutil import from_epoch_ns, kst, now_kst, to_epoch_ns, to_kst

log = logging.getLogger(__name__)

# H0STCNT0 필드 위치
_T_SYMBOL, _T_TIME, _T_PRICE, _T_QTY, _T_SIDE = 0, 1, 2, 12, 21
_T_MIN_FIELDS = _T_SIDE + 1  # 문서상 46개. 레코드 길이는 전체 필드 수 ÷ 건수로 구한다
# H0STASP0 필드 위치: 0 종목, 1 시각, 2 시간구분, 3~12 매도호가 1~10, 13~22 매수호가 1~10, 23~32 매도잔량, 33~42 매수잔량
_B_SYMBOL, _B_TIME, _B_ASK_PX, _B_BID_PX, _B_ASK_QTY, _B_BID_QTY = 0, 1, 3, 13, 23, 33
_B_MIN_FIELDS = _B_BID_QTY + BOOK_LEVELS  # 문서상 59개
_SIDE = {"1": 1, "5": -1}


@dataclass(frozen=True)
class RealtimeSettings:
    """config/kis.yaml realtime. 시각은 KST 벽시계, 시간은 초."""

    context_symbols: tuple[str, ...]
    tick_tr_id: str
    book_tr_id: str
    session_start: dt.time
    session_end: dt.time
    flush_seconds: float
    reconnect_base_seconds: float
    reconnect_max_seconds: float
    idle_reconnect_seconds: float


def load_realtime_settings(config_dir: Path | None = None) -> RealtimeSettings:
    """kis.yaml 의 realtime 을 읽는다. 검증: 시작 < 끝, 주기·대기 양수."""
    data = read_config("kis.yaml", config_dir)
    try:
        r = data["realtime"]
        s = RealtimeSettings(
            context_symbols=tuple(str(c) for c in r.get("context_symbols") or []),
            tick_tr_id=str(r["tr_ids"]["tick"]),
            book_tr_id=str(r["tr_ids"]["orderbook"]),
            session_start=parse_hhmm(r["session_start"], "session_start"),
            session_end=parse_hhmm(r["session_end"], "session_end"),
            flush_seconds=float(r["flush_seconds"]),
            reconnect_base_seconds=float(r["reconnect_base_seconds"]),
            reconnect_max_seconds=float(r["reconnect_max_seconds"]),
            idle_reconnect_seconds=float(r["idle_reconnect_seconds"]),
        )
    except KeyError as e:
        raise ConfigError(f"kis.yaml realtime 에 필수 항목이 없습니다: {e}") from e
    if not s.session_start < s.session_end:
        raise ConfigError("realtime session_start < session_end 이어야 합니다")
    if min(s.flush_seconds, s.reconnect_base_seconds, s.reconnect_max_seconds, s.idle_reconnect_seconds) <= 0:
        raise ConfigError("realtime 주기·대기 시간은 양수여야 합니다")
    return s


# ----- 메시지 -----

def subscribe_message(approval_key: str, tr_id: str, symbol: str, subscribe: bool = True) -> str:
    """구독(또는 해제) 요청 JSON 문자열."""
    return json.dumps({
        "header": {"approval_key": approval_key, "custtype": "P", "tr_type": "1" if subscribe else "2",
                   "content-type": "utf-8"},
        "body": {"input": {"tr_id": tr_id, "tr_key": symbol}},
    })


@dataclass(frozen=True)
class WsFrame:
    """데이터 프레임 1개. tr_id 와 레코드 목록 (레코드 = 필드 문자열 목록)."""

    tr_id: str
    records: list[list[str]]


def parse_data(text: str, min_fields: dict[str, int]) -> WsFrame | None:
    """'0|TR_ID|건수|f1^f2^...' 형식을 레코드로 나눈다. 암호화(1|)·JSON·모르는 tr_id 면 None.

    입력: min_fields tr_id → 레코드당 최소 필드 수. 레코드 길이 = 전체 필드 수 ÷ 건수
    """
    if not text or text[0] != "0":
        return None
    parts = text.split("|", 3)
    if len(parts) != 4 or parts[1] not in min_fields:
        return None
    tr_id, count, payload = parts[1], int(parts[2]), parts[3]
    fields = payload.split("^")
    n = len(fields) // count if count > 0 else 0
    if n < min_fields[tr_id] or n * count != len(fields):
        raise ValueError(f"{tr_id} 필드 수가 맞지 않습니다: {len(fields)} 개, {count} 건")
    return WsFrame(tr_id, [fields[i * n:(i + 1) * n] for i in range(count)])


def _ts(day: dt.date, hhmmss: str) -> int:
    t = dt.time(int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6]))
    return to_epoch_ns(kst(day, t))


def tick_row(fields: Sequence[str], day: dt.date) -> dict[str, Any]:
    """H0STCNT0 레코드 → TICK_COLUMNS 행. day: 받은 날(KST)."""
    return {"ts": _ts(day, fields[_T_TIME]), "symbol": fields[_T_SYMBOL], "price": int(fields[_T_PRICE]),
            "qty": int(fields[_T_QTY]), "side": _SIDE.get(fields[_T_SIDE].strip(), 0)}


def book_row(fields: Sequence[str], day: dt.date) -> dict[str, Any]:
    """H0STASP0 레코드 → ORDERBOOK_COLUMNS 행."""
    row: dict[str, Any] = {"ts": _ts(day, fields[_B_TIME]), "symbol": fields[_B_SYMBOL]}
    for i in range(BOOK_LEVELS):
        row[f"ask_px_{i + 1}"] = int(fields[_B_ASK_PX + i])
        row[f"ask_qty_{i + 1}"] = int(fields[_B_ASK_QTY + i])
    for i in range(BOOK_LEVELS):
        row[f"bid_px_{i + 1}"] = int(fields[_B_BID_PX + i])
        row[f"bid_qty_{i + 1}"] = int(fields[_B_BID_QTY + i])
    return row


def book_row_valid(row: dict[str, Any]) -> bool:
    """스키마 검증을 통과하는 호가인지 (호가가 비는 동시호가·상하한가 때는 False. 원문에는 남아 있다)."""
    try:
        validate_orderbook(pd.DataFrame([row]))
    except SchemaError:
        return False
    return True


# ----- 수집기 -----

class WsIdleError(ConnectionError):
    """idle_reconnect_seconds 동안 메시지가 없어 연결이 죽은 것으로 볼 때."""


class WsConnection(Protocol):
    async def send(self, message: str) -> None: ...
    async def recv(self) -> str | bytes: ...


Connect = Callable[[str], Any]  # url → async context manager 가 WsConnection 을 준다


@dataclass
class CollectStats:
    """수집 통계. ticks·books: 저장한 행 수, book_dropped: 검증 실패로 part 에서 뺀 호가 수,
    bad_records: 필드 해석에 실패한 레코드 수 (원문에는 남는다)."""

    messages: int = 0
    ticks: int = 0
    books: int = 0
    book_dropped: int = 0
    bad_records: int = 0
    reconnects: int = 0
    parts: int = 0


class RealtimeCollector:
    """체결·호가 실시간 수집기.

    입력: settings, symbols (구독할 종목), tick_dir (raw/ticks), book_dir (raw/orderbook),
          clock (aware datetime), sleep (비동기 대기, 테스트에서 바꾼다)
    """

    def __init__(self, settings: RealtimeSettings, symbols: Sequence[str], tick_dir: Path, book_dir: Path,
                 clock: Callable[[], dt.datetime] = now_kst,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        if not symbols:
            raise ValueError("구독할 종목이 없습니다")
        self.settings = settings
        self.symbols = list(dict.fromkeys(symbols))
        self.dirs = {settings.tick_tr_id: tick_dir, settings.book_tr_id: book_dir, "_unparsed": tick_dir}
        self.min_fields = {settings.tick_tr_id: _T_MIN_FIELDS, settings.book_tr_id: _B_MIN_FIELDS}
        self._clock = clock
        self._sleep = sleep
        self._ticks: list[dict[str, Any]] = []
        self._books: list[dict[str, Any]] = []
        self._raw: dict[tuple[str, str, dt.date], TextIO] = {}
        self._run_tag = f"ws-{to_kst(clock()):%H%M%S}-{os.getpid()}"
        self.stats = CollectStats()

    # ----- 원문 -----

    def _raw_file(self, tr_id: str, symbol: str, day: dt.date) -> TextIO:
        key = (tr_id, symbol, day)
        f = self._raw.get(key)
        if f is None:
            folder = storage.day_dir(self.dirs[tr_id], symbol, day)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self._run_tag}.txt"
            f = path.open("a", encoding="utf-8", buffering=1)  # 실행마다 새 이름, 줄 단위로 바로 쓴다
            self._raw[key] = f
        return f

    def close(self) -> None:
        for f in self._raw.values():
            f.close()
        self._raw.clear()

    # ----- 메시지 처리 -----

    async def handle(self, ws: WsConnection, message: str | bytes) -> None:
        """메시지 1개 처리: PINGPONG 응답, 구독 응답 기록, 데이터 원문 저장과 해석."""
        text = message.decode("utf-8") if isinstance(message, bytes) else message
        self.stats.messages += 1
        if text.startswith("{"):
            body = json.loads(text)
            header = body.get("header") or {}
            if header.get("tr_id") == "PINGPONG":
                await ws.send(text)
                return
            out = body.get("body") or {}
            level = logging.INFO if out.get("rt_cd") == "0" else logging.ERROR
            log.log(level, "구독 응답 %s %s: %s", header.get("tr_id"), header.get("tr_key"), out.get("msg1"))
            return
        try:
            frame = parse_data(text, self.min_fields)
        except ValueError as e:  # 원문은 남기고 해석만 건너뛴다
            log.error("메시지 해석 실패: %s", e)
            frame = None
            self._raw_file("_unparsed", "_unparsed", to_kst(self._clock()).date()).write(text + "\n")
        if frame is None:
            log.debug("처리하지 않는 메시지: %.40s", text)
            return
        day = to_kst(self._clock()).date()
        symbols = {rec[0] for rec in frame.records}
        for sym in symbols:
            self._raw_file(frame.tr_id, sym, day).write(text + "\n")
        for rec in frame.records:
            try:
                if frame.tr_id == self.settings.tick_tr_id:
                    self._ticks.append(tick_row(rec, day))
                    continue
                row = book_row(rec, day)
            except (ValueError, IndexError) as e:  # 원문에는 남아 있다
                self.stats.bad_records += 1
                log.warning("%s 레코드 해석 실패: %s", frame.tr_id, e)
                continue
            if book_row_valid(row):
                self._books.append(row)
            else:
                self.stats.book_dropped += 1

    async def flush(self) -> None:
        """쌓인 레코드를 종목·일자별 새 part 로 내린다."""
        ticks, books = self._ticks, self._books
        self._ticks, self._books = [], []
        if ticks or books:
            await asyncio.to_thread(self._write, ticks, books)

    def _write(self, ticks: list[dict[str, Any]], books: list[dict[str, Any]]) -> None:
        for rows, base, validate, kind in ((ticks, self.dirs[self.settings.tick_tr_id], validate_ticks, "ticks"),
                                           (books, self.dirs[self.settings.book_tr_id], validate_orderbook, "books")):
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df["day"] = [to_kst(from_epoch_ns(int(t))).date() for t in df["ts"]]
            for (sym, day), g in df.groupby(["symbol", "day"], sort=False):
                out = validate(g.drop(columns="day").sort_values("ts", kind="stable"))
                storage.append_part(out, base, str(sym), day)
                self.stats.parts += 1
                if kind == "ticks":
                    self.stats.ticks += len(out)
                else:
                    self.stats.books += len(out)

    # ----- 실행 -----

    def _subscriptions(self, approval_key: str) -> list[str]:
        return [subscribe_message(approval_key, tr, sym)
                for sym in self.symbols for tr in (self.settings.tick_tr_id, self.settings.book_tr_id)]

    async def run(self, connect: Connect, url: str, approval_key: str, stop_at: dt.datetime) -> CollectStats:
        """stop_at 까지 받는다. 끊기면 다시 접속해 구독을 복구한다. 끝나면 남은 레코드를 내리고 파일을 닫는다."""
        attempt = 0
        last_flush = self._clock()
        try:
            while self._clock() < stop_at:
                try:
                    async with connect(url) as ws:
                        for msg in self._subscriptions(approval_key):
                            await ws.send(msg)
                        log.info("WebSocket 접속, 구독 %d건", len(self.symbols) * 2)
                        attempt = 0
                        last_message = self._clock()
                        while self._clock() < stop_at:
                            try:
                                message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            except TimeoutError:
                                message = None
                            if message is not None:
                                last_message = self._clock()
                                await self.handle(ws, message)
                            idle = (self._clock() - last_message).total_seconds()
                            if idle >= self.settings.idle_reconnect_seconds:
                                raise WsIdleError(f"{idle:.0f}초 동안 메시지 없음")
                            if (self._clock() - last_flush).total_seconds() >= self.settings.flush_seconds:
                                await self.flush()
                                last_flush = self._clock()
                except (OSError, EOFError, WebSocketException) as e:
                    await self.flush()
                    last_flush = self._clock()
                    wait = min(self.settings.reconnect_base_seconds * 2 ** attempt, self.settings.reconnect_max_seconds)
                    attempt += 1
                    self.stats.reconnects += 1
                    log.warning("WebSocket 끊김 (%s), %.0f초 뒤 다시 접속", type(e).__name__, wait)
                    await self._sleep(wait)
        finally:
            await self.flush()
            self.close()
        return self.stats

