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

# H0STCNT0(체결) 필드 위치: 0 종목코드, 1 체결시각 HHMMSS, 2 현재가, 12 체결량, 21 체결구분
# (2026-10-22 실제 원문으로 확인. 레코드는 47개 필드로 왔다)
TICK_FIELD_SYMBOL, TICK_FIELD_TIME, TICK_FIELD_PRICE, TICK_FIELD_QTY, TICK_FIELD_SIDE = 0, 1, 2, 12, 21
TICK_MIN_FIELDS = TICK_FIELD_SIDE + 1  # 문서상 46개. 레코드 길이는 전체 필드 수 ÷ 건수로 구한다
# H0STASP0(호가) 필드 위치: 0 종목, 1 시각, 2 시간구분, 3~12 매도호가 1~10, 13~22 매수호가 1~10,
# 23~32 매도잔량, 33~42 매수잔량 (2026-10-22 장중 원문으로 확인. 레코드는 63개 필드로 왔다)
BOOK_FIELD_SYMBOL, BOOK_FIELD_TIME = 0, 1
BOOK_FIELD_ASK_PRICE, BOOK_FIELD_BID_PRICE, BOOK_FIELD_ASK_QTY, BOOK_FIELD_BID_QTY = 3, 13, 23, 33
BOOK_MIN_FIELDS = BOOK_FIELD_BID_QTY + BOOK_LEVELS  # 문서상 59개
# 체결구분 코드 → 체결 주도 방향 (+1 매수 주도, −1 매도 주도). 목록에 없으면(3 장전 등) 0
_TRADE_SIDE_BY_CODE = {"1": 1, "5": -1}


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
    # 첫 글자 0 = 평문 데이터, 1 = 암호화(체결통보 등, 쓰지 않음), { = JSON 제어 메시지
    if not text or text[0] != "0":
        return None
    # 앞의 세 칸(암호화 여부|TR_ID|건수)만 자르고 나머지는 데이터 덩어리로 둔다
    sections = text.split("|", 3)
    if len(sections) != 4 or sections[1] not in min_fields:
        return None
    tr_id, record_count, payload = sections[1], int(sections[2]), sections[3]
    # 여러 레코드가 ^ 로 이어 붙어 온다. 레코드 하나의 길이 = 전체 필드 수 ÷ 건수
    fields = payload.split("^")
    record_length = len(fields) // record_count if record_count > 0 else 0
    if record_length < min_fields[tr_id] or record_length * record_count != len(fields):
        raise ValueError(f"{tr_id} 필드 수가 맞지 않습니다: {len(fields)} 개, {record_count} 건")
    return WsFrame(tr_id, [fields[index * record_length:(index + 1) * record_length]
                           for index in range(record_count)])


def _epoch_ns_at(day: dt.date, hhmmss: str) -> int:
    """받은 날짜 + KIS 시각 'HHMMSS' → epoch 나노초 (KIS 는 날짜를 따로 주지 않는다)."""
    wall_time = dt.time(int(hhmmss[0:2]), int(hhmmss[2:4]), int(hhmmss[4:6]))
    return to_epoch_ns(kst(day, wall_time))


def tick_row(fields: Sequence[str], day: dt.date) -> dict[str, Any]:
    """H0STCNT0 레코드 → TICK_COLUMNS 행. day: 받은 날(KST)."""
    return {"ts": _epoch_ns_at(day, fields[TICK_FIELD_TIME]), "symbol": fields[TICK_FIELD_SYMBOL],
            "price": int(fields[TICK_FIELD_PRICE]),
            "qty": int(fields[TICK_FIELD_QTY]), "side": _TRADE_SIDE_BY_CODE.get(fields[TICK_FIELD_SIDE].strip(), 0)}


def book_row(fields: Sequence[str], day: dt.date) -> dict[str, Any]:
    """H0STASP0 레코드 → ORDERBOOK_COLUMNS 행."""
    row: dict[str, Any] = {"ts": _epoch_ns_at(day, fields[BOOK_FIELD_TIME]), "symbol": fields[BOOK_FIELD_SYMBOL]}
    # 매도 1~10호가: 가격은 올라가고(1호가가 가장 싸다), 잔량은 같은 단계 위치에 있다
    for level in range(BOOK_LEVELS):
        row[f"ask_px_{level + 1}"] = int(fields[BOOK_FIELD_ASK_PRICE + level])
        row[f"ask_qty_{level + 1}"] = int(fields[BOOK_FIELD_ASK_QTY + level])
    # 매수 1~10호가: 가격은 내려간다(1호가가 가장 비싸다)
    for level in range(BOOK_LEVELS):
        row[f"bid_px_{level + 1}"] = int(fields[BOOK_FIELD_BID_PRICE + level])
        row[f"bid_qty_{level + 1}"] = int(fields[BOOK_FIELD_BID_QTY + level])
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
    """수집기가 쓰는 WebSocket 연결의 최소 모양 (테스트에서 가짜 연결로 바꿔 끼운다)."""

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
        # 같은 종목을 두 번 구독하지 않게 순서를 지키며 중복을 없앤다
        self.symbols = list(dict.fromkeys(symbols))
        # TR 별 저장 폴더. 해석에 실패한 원문은 raw/ticks/_unparsed/ 에 따로 모은다
        self.dirs = {settings.tick_tr_id: tick_dir, settings.book_tr_id: book_dir, "_unparsed": tick_dir}
        # TR 별 레코드 최소 필드 수 (이보다 짧으면 형식이 바뀐 것)
        self.min_fields = {settings.tick_tr_id: TICK_MIN_FIELDS, settings.book_tr_id: BOOK_MIN_FIELDS}
        self._clock = clock
        self._sleep = sleep
        # 아직 parquet 로 내리지 않은 해석 결과
        self._pending_ticks: list[dict[str, Any]] = []
        self._pending_books: list[dict[str, Any]] = []
        # (TR, 종목, 날짜) → 열어 둔 원문 파일
        self._raw_files: dict[tuple[str, str, dt.date], TextIO] = {}
        # 원문 파일 이름표: 시작 시각과 프로세스 번호 (실행마다 새 파일 → 이전 원문을 건드리지 않는다)
        self._run_tag = f"ws-{to_kst(clock()):%H%M%S}-{os.getpid()}"
        self.stats = CollectStats()

    # ----- 원문 -----

    def _raw_file(self, tr_id: str, symbol: str, day: dt.date) -> TextIO:
        """그 TR·종목·날짜의 원문 파일 (처음이면 연다). 줄 단위 버퍼라 한 줄 쓰면 바로 디스크로 간다."""
        key = (tr_id, symbol, day)
        raw_file = self._raw_files.get(key)
        if raw_file is None:
            folder = storage.day_dir(self.dirs[tr_id], symbol, day)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self._run_tag}.txt"
            raw_file = path.open("a", encoding="utf-8", buffering=1)
            self._raw_files[key] = raw_file
        return raw_file

    def close(self) -> None:
        """열어 둔 원문 파일을 모두 닫는다."""
        for raw_file in self._raw_files.values():
            raw_file.close()
        self._raw_files.clear()

    # ----- 메시지 처리 -----

    async def handle(self, ws: WsConnection, message: str | bytes) -> None:
        """메시지 1개 처리: PINGPONG 응답, 구독 응답 기록, 데이터 원문 저장과 해석."""
        text = message.decode("utf-8") if isinstance(message, bytes) else message
        self.stats.messages += 1
        # JSON 메시지 = 제어 메시지 (PINGPONG, 구독 응답)
        if text.startswith("{"):
            body = json.loads(text)
            header = body.get("header") or {}
            # 서버가 연결 확인용으로 보내는 PINGPONG 은 받은 그대로 돌려보내야 연결이 유지된다
            if header.get("tr_id") == "PINGPONG":
                await ws.send(text)
                return
            response_body = body.get("body") or {}
            level = logging.INFO if response_body.get("rt_cd") == "0" else logging.ERROR
            log.log(level, "구독 응답 %s %s: %s", header.get("tr_id"), header.get("tr_key"), response_body.get("msg1"))
            return
        try:
            frame = parse_data(text, self.min_fields)
        except ValueError as e:
            # 형식이 맞지 않으면 해석은 건너뛰지만 원문은 남겨 나중에 다시 해석할 수 있게 한다
            log.error("메시지 해석 실패: %s", e)
            frame = None
            self._raw_file("_unparsed", "_unparsed", to_kst(self._clock()).date()).write(text + "\n")
        if frame is None:
            log.debug("처리하지 않는 메시지: %.40s", text)
            return
        # KIS 는 시각만 주므로 받은 날(KST)을 날짜로 쓴다
        day = to_kst(self._clock()).date()
        # 원문을 먼저 저장한다 (해석이 틀려도 원문으로 다시 만들 수 있게)
        for symbol in {record[0] for record in frame.records}:
            self._raw_file(frame.tr_id, symbol, day).write(text + "\n")
        for record in frame.records:
            try:
                if frame.tr_id == self.settings.tick_tr_id:
                    self._pending_ticks.append(tick_row(record, day))
                    continue
                book = book_row(record, day)
            except (ValueError, IndexError) as e:
                # 숫자가 아닌 값 등: 이 레코드만 건너뛴다 (원문에는 남아 있다)
                self.stats.bad_records += 1
                log.warning("%s 레코드 해석 실패: %s", frame.tr_id, e)
                continue
            # 동시호가·상하한가처럼 호가가 비면 스키마를 통과하지 못한다 → parquet 에서는 빼고 원문에만 둔다
            if book_row_valid(book):
                self._pending_books.append(book)
            else:
                self.stats.book_dropped += 1

    async def flush(self) -> None:
        """쌓인 레코드를 종목·일자별 새 part 로 내린다."""
        # 목록을 먼저 바꿔치기해서, 쓰는 동안 들어오는 레코드는 다음 번에 내린다
        ticks, books = self._pending_ticks, self._pending_books
        self._pending_ticks, self._pending_books = [], []
        if ticks or books:
            # parquet 쓰기는 블로킹이라 이벤트 루프 밖 스레드에서 한다 (그동안에도 메시지를 받는다)
            await asyncio.to_thread(self._write_parts, ticks, books)

    def _write_parts(self, ticks: list[dict[str, Any]], books: list[dict[str, Any]]) -> None:
        """체결·호가 행을 종목·날짜별로 나눠 검증하고 part 파일로 추가한다."""
        jobs = ((ticks, self.dirs[self.settings.tick_tr_id], validate_ticks, "ticks"),
                (books, self.dirs[self.settings.book_tr_id], validate_orderbook, "books"))
        for rows, base_dir, validate, kind in jobs:
            if not rows:
                continue
            frame = pd.DataFrame(rows)
            # 자정을 넘겨 도는 경우를 대비해 행마다 KST 날짜를 구해 날짜별로 나눈다
            frame["day"] = [to_kst(from_epoch_ns(int(ts))).date() for ts in frame["ts"]]
            for (symbol, day), group in frame.groupby(["symbol", "day"], sort=False):
                validated = validate(group.drop(columns="day").sort_values("ts", kind="stable"))
                storage.append_part(validated, base_dir, str(symbol), day)
                self.stats.parts += 1
                if kind == "ticks":
                    self.stats.ticks += len(validated)
                else:
                    self.stats.books += len(validated)

    # ----- 실행 -----

    def _subscriptions(self, approval_key: str) -> list[str]:
        """종목마다 체결·호가 두 건의 구독 요청."""
        return [subscribe_message(approval_key, tr_id, symbol)
                for symbol in self.symbols for tr_id in (self.settings.tick_tr_id, self.settings.book_tr_id)]

    async def run(self, connect: Connect, url: str, approval_key: str, stop_at: dt.datetime) -> CollectStats:
        """stop_at 까지 받는다. 끊기면 다시 접속해 구독을 복구한다. 끝나면 남은 레코드를 내리고 파일을 닫는다."""
        reconnect_attempt = 0
        last_flush = self._clock()
        try:
            # 바깥 고리: 접속 1회 = 한 바퀴. 끊기면 기다렸다가 다시 접속한다
            while self._clock() < stop_at:
                try:
                    async with connect(url) as ws:
                        # 접속할 때마다 구독을 다시 보낸다 (새 연결에는 이전 구독이 없다)
                        for request in self._subscriptions(approval_key):
                            await ws.send(request)
                        log.info("WebSocket 접속, 구독 %d건", len(self.symbols) * 2)
                        reconnect_attempt = 0
                        last_message = self._clock()
                        # 안쪽 고리: 1초씩 기다리며 메시지를 받는다 (멈춤 시각·무응답·저장 주기를 자주 확인하려고)
                        while self._clock() < stop_at:
                            try:
                                message = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            except TimeoutError:
                                message = None
                            if message is not None:
                                last_message = self._clock()
                                await self.handle(ws, message)
                            # 무응답 감시: 소켓은 열려 있는데 데이터가 끊긴 경우(테더링 경로 변경 등)를 잡는다
                            idle_seconds = (self._clock() - last_message).total_seconds()
                            if idle_seconds >= self.settings.idle_reconnect_seconds:
                                raise WsIdleError(f"{idle_seconds:.0f}초 동안 메시지 없음")
                            # 저장 주기마다 쌓인 레코드를 part 로 내린다
                            if (self._clock() - last_flush).total_seconds() >= self.settings.flush_seconds:
                                await self.flush()
                                last_flush = self._clock()
                except (OSError, EOFError, WebSocketException) as e:
                    # 끊긴 동안 쌓인 것을 먼저 저장하고, 지수 백오프(1, 2, 4 … 최대 60초)로 기다린다
                    await self.flush()
                    last_flush = self._clock()
                    wait_seconds = min(self.settings.reconnect_base_seconds * 2 ** reconnect_attempt,
                                       self.settings.reconnect_max_seconds)
                    reconnect_attempt += 1
                    self.stats.reconnects += 1
                    log.warning("WebSocket 끊김 (%s), %.0f초 뒤 다시 접속", type(e).__name__, wait_seconds)
                    await self._sleep(wait_seconds)
        finally:
            # 어떤 이유로 끝나든 남은 레코드를 저장하고 원문 파일을 닫는다
            await self.flush()
            self.close()
        return self.stats
