"""KIS 브로커 (모의투자 서버 전용).

- Broker 인터페이스를 KIS REST 주문·조회로 구현한다. 동기 KisRestClient 호출은 asyncio.to_thread 로
  이벤트 루프 밖에서 하고, asyncio.Lock 으로 한 번에 하나씩 보낸다 (APP KEY 하나의 호출 한도를 나눠 쓴다)
- 체결은 poll() 이 일별 주문체결 조회로 누적 체결수량 변화를 찾아 Order 상태 머신(orders.py)에 반영한다
  (WebSocket 체결통보를 붙이기 전까지 쓰는 방식)
- 주문 결과를 모를 때(KisOrderUnknownError)는 다시 보내지 않고 주문체결 조회로 접수 여부를 확인한다
- 수수료·거래세는 KIS 응답이 아닌 mps.common.costs 로 계산한다 (원장·백테스트와 같은 규칙)
- 응답 필드 이름은 KIS 문서 기준이며, 모의 서버 실제 응답으로 확인한다 (scripts/paper_order_test.py)

주문 검증 (보내기 전 거부 사유): 기준가 없음, 호가단위 위반, 가격제한폭 밖
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mps.collect.kis_rest import KisApiError, KisOrderUnknownError, KisResponse, KisRestClient
from mps.common.config import ConfigError, Costs, read_config
from mps.common.costs import fill_cost
from mps.common.ticks import is_valid_price, price_limits
from mps.common.timeutil import now_kst, to_kst
from mps.execution.broker import Broker, FillCallback, Position
from mps.execution.orders import Execution, Order

log = logging.getLogger(__name__)

ORDER_CASH_PATH = "/uapi/domestic-stock/v1/trading/order-cash"
ORDER_CANCEL_PATH = "/uapi/domestic-stock/v1/trading/order-rvsecncl"
DAILY_CCLD_PATH = "/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
BALANCE_PATH = "/uapi/domestic-stock/v1/trading/inquire-balance"
PSBL_ORDER_PATH = "/uapi/domestic-stock/v1/trading/inquire-psbl-order"

_TR_KEYS = ("buy", "sell", "cancel", "daily_ccld", "balance", "psbl_order")
_ORD_DVSN = {"limit": "00", "market": "01"}
_SIDE_CODE = {"sell": "01", "buy": "02"}  # 일별 주문체결 조회 sll_buy_dvsn_cd
_MAX_PAGES = 20


@dataclass(frozen=True)
class KisOrderSettings:
    """config/kis.yaml orders. tr_ids: 용도 → TR ID, poll_interval_seconds: 체결 확인 조회 주기 (초)."""

    tr_ids: Mapping[str, str]
    poll_interval_seconds: float


def load_order_settings(mode: str, config_dir: Path | None = None) -> KisOrderSettings:
    """mode(paper|live) 의 주문 TR ID 를 읽는다. 빠진 TR ID 가 있으면 ConfigError (live 는 비어 있다)."""
    data = read_config("kis.yaml", config_dir)
    try:
        orders = data["orders"]
        tr_ids = dict(orders["tr_ids"].get(mode) or {})
        poll = float(orders["poll_interval_seconds"])
    except KeyError as e:
        raise ConfigError(f"kis.yaml orders 에 필수 항목이 없습니다: {e}") from e
    missing = [key for key in _TR_KEYS if not tr_ids.get(key)]
    if missing:
        raise ConfigError(f"kis.yaml orders.tr_ids.{mode} 에 없는 항목: {missing}")
    if poll <= 0:
        raise ConfigError("poll_interval_seconds 는 양수여야 합니다")
    return KisOrderSettings(tr_ids={key: str(tr_ids[key]) for key in _TR_KEYS}, poll_interval_seconds=poll)


@dataclass
class KisOrderRef:
    """KIS 쪽 주문 식별자. orgno: 주문조직번호(KRX_FWDG_ORD_ORGNO), odno: 주문번호."""

    orgno: str
    odno: str


def _int(row: Mapping[str, Any], key: str) -> int:
    value = str(row.get(key) or "0").strip()
    return int(float(value)) if value else 0


class KisBroker(Broker):
    """KIS 모의투자 브로커.

    입력: client (KisRestClient, mode 가 paper 여야 한다), costs, settings (None 이면 설정 파일에서),
          clock (aware datetime, 체결 시각 기록용)
    """

    def __init__(self, client: KisRestClient, costs: Costs, settings: KisOrderSettings | None = None,
                 clock: Callable[[], dt.datetime] = now_kst) -> None:
        if client.settings.mode != "paper":
            raise ValueError(f"KisBroker 는 모의투자(paper)에서만 만든다 (mode={client.settings.mode})")
        creds = client.credentials
        if not creds.account_no or not creds.account_product_code:
            raise ValueError("계좌번호(KIS_ACCOUNT_NO, KIS_ACCOUNT_PRODUCT_CODE)가 필요합니다")
        self.client = client
        self.costs = costs
        self.settings = settings or load_order_settings(client.settings.mode)
        self._clock = clock
        self._lock = asyncio.Lock()
        self._orders: dict[str, Order] = {}
        self._refs: dict[str, KisOrderRef] = {}
        self._open: list[str] = []
        self._limits: dict[str, tuple[int, int]] = {}
        self._callbacks: list[FillCallback] = []

    # ----- 기준가 -----

    def set_reference(self, symbol: str, prev_close: int) -> None:
        """당일 가격제한폭 기준(전일 종가, 원)을 정한다. 장 시작 전에 부른다."""
        self._limits[symbol] = price_limits(prev_close, self.costs.price_limit_rate, self.costs.tick_size_table)

    def limits(self, symbol: str) -> tuple[int, int]:
        """(하한가, 상한가). set_reference 를 부르지 않았으면 KeyError."""
        return self._limits[symbol]

    def kis_ref(self, order_id: str) -> tuple[str, str] | None:
        """(주문조직번호, 주문번호). 아직 KIS 에 접수되지 않았으면 None."""
        ref = self._refs.get(order_id)
        return (ref.orgno, ref.odno) if ref else None

    # ----- 호출 -----

    def _account(self) -> dict[str, str]:
        creds = self.client.credentials
        return {"CANO": creds.account_no, "ACNT_PRDT_CD": creds.account_product_code}

    async def _get(self, path: str, tr_key: str, params: Mapping[str, str], tr_cont: str = "") -> KisResponse:
        async with self._lock:
            return await asyncio.to_thread(self.client.get, path, self.settings.tr_ids[tr_key], params, tr_cont)

    async def _post(self, path: str, tr_key: str, body: Mapping[str, str]) -> KisResponse:
        async with self._lock:
            return await asyncio.to_thread(self.client.post, path, self.settings.tr_ids[tr_key], body)

    # ----- Broker 인터페이스 -----

    def on_fill(self, callback: FillCallback) -> None:
        self._callbacks.append(callback)

    def off_fill(self, callback: FillCallback) -> None:
        self._callbacks = [registered for registered in self._callbacks if registered != callback]

    async def submit(self, order: Order, now: dt.datetime) -> Order:
        """현금 주문을 보낸다. 반환 상태는 ACCEPTED 또는 REJECTED."""
        self._orders[order.order_id] = order
        reason = self._validate(order)
        if reason:
            order.reject(reason, now)
            return order
        body = {
            **self._account(),
            "PDNO": order.symbol,
            "ORD_DVSN": _ORD_DVSN[order.order_type],
            "ORD_QTY": str(order.qty),
            "ORD_UNPR": str(order.limit_price or 0),
        }
        try:
            response = await self._post(ORDER_CASH_PATH, order.side, body)
        except KisOrderUnknownError as e:
            log.warning("%s 주문 결과 불명 (%s), 주문체결 조회로 확인", order.order_id, e)
            row = await self._find_unknown(order, now)
            if row is None:
                order.reject("unknown_outcome_not_found", now)
                log.error("%s 결과 불명 주문이 조회에 없어 거부로 처리. 다음 조회에서 모르는 주문이 보이면 경고한다",
                          order.order_id)
                return order
            self._refs[order.order_id] = KisOrderRef(str(row.get("ord_gno_brno", "")), str(row["odno"]))
        except KisApiError as e:
            order.reject(f"kis:{e.code}", now)
            log.warning("%s KIS 주문 거부: %s", order.order_id, e)
            return order
        else:
            output = response.body.get("output") or {}
            # 접수 응답의 주문조직번호·주문번호: 취소·체결 조회에 필요하다
            self._refs[order.order_id] = KisOrderRef(str(output.get("KRX_FWDG_ORD_ORGNO", "")),
                                                     str(output.get("ODNO", "")))
        order.accept(now)
        self._open.append(order.order_id)
        return order

    async def cancel(self, order_id: str, now: dt.datetime) -> Order:
        """남은 수량을 모두 취소한다. 취소 전에 체결된 수량은 poll 로 먼저 반영한다.

        KIS 가 취소를 거부하면(이미 체결 등) 조회 결과대로 상태를 맞추고 그대로 돌려준다.
        """
        order = self._orders[order_id]
        if order.is_terminal:
            return order
        ref = self._refs[order_id]
        body = {
            **self._account(),
            "KRX_FWDG_ORD_ORGNO": ref.orgno,
            "ORGN_ODNO": ref.odno,
            "ORD_DVSN": _ORD_DVSN[order.order_type],
            "RVSE_CNCL_DVSN_CD": "02",  # 취소
            "ORD_QTY": "0",
            "ORD_UNPR": "0",
            "QTY_ALL_ORD_YN": "Y",      # 잔량 전부
        }
        try:
            await self._post(ORDER_CANCEL_PATH, "cancel", body)
        except KisApiError as e:
            log.warning("%s 취소 요청 실패 또는 불명 (%s), 조회로 상태 확인", order_id, e)
        # 조회에 취소 확인이 아직 없으면 ACCEPTED/PARTIALLY_FILLED 로 남고, 다음 poll 이 맞춘다
        await self.poll(now)
        return order

    async def get_order(self, order_id: str) -> Order:
        return self._orders[order_id]

    async def positions(self) -> dict[str, Position]:
        """잔고 조회. cost 는 KIS 매입금액(원, 수수료 제외)이다."""
        positions: dict[str, Position] = {}
        for row in await self._paged(BALANCE_PATH, "balance", {
            **self._account(), "AFHR_FLPR_YN": "N", "OFL_YN": "", "INQR_DVSN": "02", "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N", "FNCG_AMT_AUTO_RDPT_YN": "N", "PRCS_DVSN": "00",
        }, "output1"):
            qty = _int(row, "hldg_qty")
            if qty > 0:
                positions[str(row["pdno"])] = Position(str(row["pdno"]), qty=qty, cost=_int(row, "pchs_amt"))
        return positions

    async def cash(self) -> int:
        """주문 가능 현금 (원, 매수 가능 조회의 ord_psbl_cash)."""
        response = await self._get(PSBL_ORDER_PATH, "psbl_order", {
            **self._account(), "PDNO": "", "ORD_UNPR": "0", "ORD_DVSN": "01",
            "CMA_EVLU_AMT_ICLD_YN": "N", "OVRS_ICLD_YN": "N",
        })
        return _int(response.body.get("output") or {}, "ord_psbl_cash")

    # ----- 체결 확인 -----

    def open_orders(self, symbol: str | None = None) -> list[Order]:
        return [self._orders[order_id] for order_id in self._open
                if symbol is None or self._orders[order_id].symbol == symbol]

    async def poll(self, now: dt.datetime | None = None) -> list[Execution]:
        """오늘 주문체결 조회로 미체결 주문의 체결·취소·거부를 반영한다. 반환: 새로 생긴 체결 목록.

        미체결 주문이 없으면 조회하지 않는다. 엔진은 poll_interval_seconds 마다 부른다.
        """
        if not self._open:
            return []
        now = now or self._clock()
        rows = await self._daily_rows(to_kst(now).date())
        # KIS 주문번호 → 그 주문의 조회 행
        row_by_odno = {str(row.get("odno", "")): row for row in rows}
        # 우리가 낸 적 없는 원주문이 있으면 알린다 (결과 불명 주문이 뒤늦게 접수된 경우 등)
        known_odnos = {ref.odno for ref in self._refs.values()}
        for row in rows:
            if str(row.get("odno", "")) not in known_odnos and not str(row.get("orgn_odno", "")).strip():
                log.warning("브로커가 모르는 KIS 주문이 있습니다: odno=%s pdno=%s", row.get("odno"), row.get("pdno"))
        # 취소 주문 행(cncl_yn=Y)이 확인된 원주문 번호들 (실서버 응답 형식은 아직 미검증)
        canceled_odnos = {str(row.get("orgn_odno", "")) for row in rows
                          if str(row.get("cncl_yn", "")).upper() == "Y" and _int(row, "tot_ccld_qty") > 0}
        new_executions: list[Execution] = []
        for order_id in list(self._open):
            order = self._orders[order_id]
            ref = self._refs[order_id]
            row = row_by_odno.get(ref.odno)
            if row is None:
                continue
            # 1) 누적 체결수량이 늘었으면 체결로 반영 (취소·거부 판정보다 먼저: 체결분은 남아야 한다)
            execution = self._apply_row(order, row, now)
            if execution is not None:
                new_executions.append(execution)
            # 2) 남은 수량이 거부·취소됐는지
            if not order.is_terminal:
                if _int(row, "rjct_qty") > 0 and order.filled_qty == 0:
                    order.reject("kis:rejected_after_accept", now)
                elif _int(row, "cncl_cfrm_qty") > 0 or ref.odno in canceled_odnos:
                    order.cancel(now)
            if order.is_terminal:
                self._open.remove(order_id)
        return new_executions

    def _apply_row(self, order: Order, row: Mapping[str, Any], now: dt.datetime) -> Execution | None:
        """누적 체결수량(tot_ccld_qty)이 늘었으면 그만큼을 체결 1건으로 반영한다.

        체결가 = (누적 체결금액 − 이미 반영한 체결금액) / 늘어난 수량. 누적 체결금액이 없으면 평균가(avg_prvs) × 누적수량.
        """
        total_filled = _int(row, "tot_ccld_qty")
        # 이번 조회에서 새로 체결된 수량 = KIS 누적 체결수량 − 이미 반영한 수량
        new_qty = total_filled - order.filled_qty
        if new_qty <= 0:
            return None
        # 새 체결분의 가격 = (누적 체결금액 − 이미 반영한 체결금액) ÷ 새 수량
        total_amount = _int(row, "tot_ccld_amt") or round(float(row.get("avg_prvs") or 0) * total_filled)
        applied_amount = sum(execution.price * execution.qty for execution in order.executions)
        price = round((total_amount - applied_amount) / new_qty)
        # 수수료·세금은 KIS 값이 아니라 공통 비용 규칙으로 (원장·백테스트와 같은 계산)
        fill = fill_cost(order.side, price, new_qty, self.costs)
        execution = Execution(ts=now, price=price, qty=new_qty, commission=fill.commission, tax=fill.tax)
        order.fill(execution)
        for callback in self._callbacks:
            callback(order, execution)
        return execution

    async def _daily_rows(self, day: dt.date) -> list[dict[str, Any]]:
        d = day.strftime("%Y%m%d")
        return await self._paged(DAILY_CCLD_PATH, "daily_ccld", {
            **self._account(), "INQR_STRT_DT": d, "INQR_END_DT": d, "SLL_BUY_DVSN_CD": "00", "INQR_DVSN": "00",
            "PDNO": "", "CCLD_DVSN": "00", "ORD_GNO_BRNO": "", "ODNO": "", "INQR_DVSN_3": "00", "INQR_DVSN_1": "",
        }, "output1")

    async def _paged(self, path: str, tr_key: str, params: Mapping[str, str], key: str) -> list[dict[str, Any]]:
        """연속 조회(tr_cont M/F)를 따라가며 key 목록을 모은다."""
        rows: list[dict[str, Any]] = []
        page_params = {**params, "CTX_AREA_FK100": "", "CTX_AREA_NK100": ""}
        tr_cont = ""
        for _ in range(_MAX_PAGES):
            response = await self._get(path, tr_key, page_params, tr_cont)
            rows.extend(row for row in (response.body.get(key) or []) if row)
            # tr_cont M/F = 다음 페이지 있음. 그 밖이면 끝
            if response.tr_cont not in ("M", "F"):
                break
            # 다음 페이지 요청에는 이번 응답의 연속 조회 키를 넣는다
            page_params = {**page_params, "CTX_AREA_FK100": str(response.body.get("ctx_area_fk100", "")),
                           "CTX_AREA_NK100": str(response.body.get("ctx_area_nk100", ""))}
            tr_cont = "N"
        return rows

    async def _find_unknown(self, order: Order, now: dt.datetime) -> dict[str, Any] | None:
        """결과 불명 주문을 오늘 주문체결 조회에서 찾는다: 모르는 주문번호 중 종목·방향·수량·가격이 같은 것."""
        known = {ref.odno for ref in self._refs.values()}
        matches = [row for row in await self._daily_rows(to_kst(now).date())
                   if str(row.get("odno", "")) not in known
                   and str(row.get("pdno", "")) == order.symbol
                   and str(row.get("sll_buy_dvsn_cd", "")) == _SIDE_CODE[order.side]
                   and _int(row, "ord_qty") == order.qty
                   and _int(row, "ord_unpr") == (order.limit_price or 0)]
        if len(matches) > 1:
            log.error("%s 결과 불명 주문 후보가 %d건, 가장 늦은 것을 고른다", order.order_id, len(matches))
        return max(matches, key=lambda row: str(row.get("ord_tmd", ""))) if matches else None

    # ----- 검증 -----

    def _validate(self, order: Order) -> str:
        if order.symbol not in self._limits:
            return "no_reference_price"
        if order.limit_price is not None:
            lower, upper = self._limits[order.symbol]
            if not is_valid_price(order.limit_price, self.costs.tick_size_table):
                return "invalid_tick"
            if not lower <= order.limit_price <= upper:
                return "outside_price_limit"
        return ""

