"""KIS 브로커 테스트. 실제 KIS 는 부르지 않고, 주문·주문체결 조회를 흉내 내는 가짜 서버를 쓴다."""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from mps.collect.kis_rest import KisRestClient, load_kis_settings
from mps.common.config import ConfigError, load_costs
from mps.common.timeutil import KST
from mps.execution.kis_broker import (
    DAILY_CCLD_PATH,
    ORDER_CANCEL_PATH,
    ORDER_CASH_PATH,
    KisBroker,
    load_order_settings,
)
from mps.execution.orders import Execution, Order, OrderStatus
from tests.test_kis_rest import CREDS, FakeTime, _token_response

COSTS = load_costs()
NOW = dt.datetime(2026, 10, 22, 9, 15, tzinfo=KST)
PREV_CLOSE = 60000  # 가격제한폭 42,000 ~ 78,000


class FakeKis:
    """주문 접수·취소와 일별 주문체결 조회를 흉내 낸다. 테스트가 rows 를 바꿔 체결을 만든다."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.cancel_rows: list[dict[str, Any]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.order_reply: list[Any] = []   # 순서대로 쓸 응답 (httpx.Response 또는 예외). 비면 정상 접수
        self.cancel_reply: httpx.Response | None = None
        self.accept_on_unknown = True      # 결과 불명일 때 서버가 실제로는 접수했는지
        self._next = 1

    def _accept(self, body: dict[str, Any], tr_id: str) -> dict[str, Any]:
        odno = f"{self._next:010d}"
        self._next += 1
        self.rows[odno] = {
            "ord_gno_brno": "00950", "odno": odno, "orgn_odno": "", "pdno": body["PDNO"],
            "sll_buy_dvsn_cd": "02" if tr_id.endswith("12U") else "01", "ord_qty": body["ORD_QTY"],
            "ord_unpr": body["ORD_UNPR"], "ord_tmd": "091500", "tot_ccld_qty": "0", "tot_ccld_amt": "0",
            "avg_prvs": "0", "rmn_qty": body["ORD_QTY"], "rjct_qty": "0", "cncl_yn": "", "cncl_cfrm_qty": "0",
        }
        return {"rt_cd": "0", "msg_cd": "40600000", "msg1": "주문 완료",
                "output": {"KRX_FWDG_ORD_ORGNO": "00950", "ODNO": odno, "ORD_TMD": "091500"}}

    def fill(self, odno: str, qty: int, price: int) -> None:
        """누적 체결수량과 누적 체결금액을 늘린다."""
        r = self.rows[odno]
        tot = int(r["tot_ccld_qty"]) + qty
        amt = int(r["tot_ccld_amt"]) + qty * price
        r.update(tot_ccld_qty=str(tot), tot_ccld_amt=str(amt), avg_prvs=str(amt / tot),
                 rmn_qty=str(int(r["ord_qty"]) - tot))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/oauth2/tokenP":
            return _token_response()
        if request.method == "POST":
            body = json.loads(request.content)
            self.posts.append((path, body))
            if path == ORDER_CASH_PATH:
                if self.order_reply:
                    reply = self.order_reply.pop(0)
                    if isinstance(reply, Exception):
                        if self.accept_on_unknown:
                            self._accept(body, request.headers["tr_id"])
                        raise reply
                    return reply
                return httpx.Response(200, json=self._accept(body, request.headers["tr_id"]))
            if path == ORDER_CANCEL_PATH:
                if self.cancel_reply is not None:
                    return self.cancel_reply
                orig = self.rows[body["ORGN_ODNO"]]
                rest = int(orig["ord_qty"]) - int(orig["tot_ccld_qty"])
                orig.update(cncl_cfrm_qty=str(rest), rmn_qty="0")
                return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "40640000", "msg1": "취소 완료",
                                                 "output": {"KRX_FWDG_ORD_ORGNO": "00950", "ODNO": "9999999999"}})
        if path == DAILY_CCLD_PATH:
            return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "", "msg1": "",
                                             "output1": list(self.rows.values()) + self.cancel_rows,
                                             "output2": {}})
        return httpx.Response(404, json={"rt_cd": "1", "msg_cd": "NOTFOUND", "msg1": path})


def _broker(tmp_path: Path, fake: FakeKis, mode: str = "paper") -> KisBroker:
    settings = dataclasses.replace(load_kis_settings(), token_cache_dir=tmp_path / "tok", mode=mode)
    ft = FakeTime()
    http = httpx.Client(base_url=settings.rest_url, transport=httpx.MockTransport(fake))
    client = KisRestClient(settings, CREDS, http=http, clock=ft.clock, sleep=ft.sleep, monotonic=ft.clock)
    broker = KisBroker(client, COSTS, load_order_settings("paper"), clock=lambda: NOW)
    broker.set_reference("005930", PREV_CLOSE)
    return broker


def _limit(qty: int = 10, price: int = 59900, side: str = "buy") -> Order:
    return Order("005930", side, qty, "limit", NOW, limit_price=price)  # type: ignore[arg-type]


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_live_mode_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _broker(tmp_path, FakeKis(), mode="live")


def test_live_tr_ids_are_not_configured() -> None:
    with pytest.raises(ConfigError):
        load_order_settings("live")


def test_accept_sends_limit_order(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    assert o.status == OrderStatus.ACCEPTED and b.kis_ref(o.order_id) == ("00950", "0000000001")
    path, body = fake.posts[0]
    assert path == ORDER_CASH_PATH
    assert body["PDNO"] == "005930" and body["ORD_DVSN"] == "00" and body["ORD_QTY"] == "10"
    assert body["ORD_UNPR"] == "59900" and body["CANO"] == CREDS.account_no


def test_market_order_sends_zero_price(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    run(b.submit(Order("005930", "sell", 3, "market", NOW), NOW))
    assert fake.posts[0][1]["ORD_DVSN"] == "01" and fake.posts[0][1]["ORD_UNPR"] == "0"


@pytest.mark.parametrize("price,reason", [(59950, "invalid_tick"), (41900, "outside_price_limit")])
def test_pre_validation_rejects_without_calling_kis(tmp_path: Path, price: int, reason: str) -> None:
    fake = FakeKis()
    o = run(_broker(tmp_path, fake).submit(_limit(price=price), NOW))
    assert o.status == OrderStatus.REJECTED and o.reject_reason == reason and not fake.posts


def test_no_reference_price_rejected(tmp_path: Path) -> None:
    fake = FakeKis()
    o = run(_broker(tmp_path, fake).submit(Order("000660", "buy", 1, "market", NOW), NOW))
    assert o.reject_reason == "no_reference_price" and not fake.posts


def test_kis_reject(tmp_path: Path) -> None:
    fake = FakeKis()
    fake.order_reply = [httpx.Response(200, json={"rt_cd": "1", "msg_cd": "40310000", "msg1": "주문가능금액 초과"})]
    o = run(_broker(tmp_path, fake).submit(_limit(), NOW))
    assert o.status == OrderStatus.REJECTED and o.reject_reason == "kis:40310000"


def test_partial_fill_then_fill_with_callback_and_costs(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    seen: list[tuple[str, Execution]] = []
    b.on_fill(lambda order, exe: seen.append((order.order_id, exe)))
    o = run(b.submit(_limit(), NOW))
    assert run(b.poll()) == []  # 체결 없음
    fake.fill("0000000001", 4, 59900)
    exes = run(b.poll())
    assert o.status == OrderStatus.PARTIALLY_FILLED and o.filled_qty == 4
    assert exes[0].price == 59900 and exes[0].qty == 4
    assert exes[0].commission == int(59900 * 4 * COSTS.commission_rate) and exes[0].tax == 0
    fake.fill("0000000001", 6, 59800)
    run(b.poll())
    assert o.status == OrderStatus.FILLED and o.filled_qty == 10
    assert [e.price for e in o.executions] == [59900, 59800]
    assert len(seen) == 2 and b.open_orders() == []


def test_sell_fill_includes_tax(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(qty=2, price=60000, side="sell"), NOW))
    fake.fill("0000000001", 2, 60000)
    run(b.poll())
    assert o.status == OrderStatus.FILLED and o.executions[0].tax > 0


def test_cancel_unfilled(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    run(b.cancel(o.order_id, NOW))
    path, body = fake.posts[-1]
    assert path == ORDER_CANCEL_PATH and body["ORGN_ODNO"] == "0000000001"
    assert body["RVSE_CNCL_DVSN_CD"] == "02" and body["QTY_ALL_ORD_YN"] == "Y"
    assert o.status == OrderStatus.CANCELED and o.filled_qty == 0 and b.open_orders() == []


def test_partial_fill_then_cancel_keeps_filled(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    fake.fill("0000000001", 3, 59900)  # 취소 직전 체결 (아직 poll 전)
    run(b.cancel(o.order_id, NOW))
    assert o.status == OrderStatus.CANCELED and o.filled_qty == 3


def test_cancel_detected_from_separate_cancel_row(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    fake.cancel_rows.append({"odno": "0000000002", "orgn_odno": "0000000001", "pdno": "005930", "cncl_yn": "Y",
                             "tot_ccld_qty": "10", "ord_qty": "10"})
    run(b.poll())
    assert o.status == OrderStatus.CANCELED


def test_cancel_refused_because_already_filled(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    fake.fill("0000000001", 10, 59900)
    fake.cancel_reply = httpx.Response(200, json={"rt_cd": "1", "msg_cd": "40330000", "msg1": "취소 가능 수량 없음"})
    run(b.cancel(o.order_id, NOW))
    assert o.status == OrderStatus.FILLED and o.filled_qty == 10


def test_reject_after_accept(tmp_path: Path) -> None:
    fake = FakeKis()
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    fake.rows["0000000001"]["rjct_qty"] = "10"
    run(b.poll())
    assert o.status == OrderStatus.REJECTED and b.open_orders() == []


def test_unknown_outcome_found_by_inquiry_is_accepted_and_not_resent(tmp_path: Path) -> None:
    fake = FakeKis()
    fake.order_reply = [httpx.ReadTimeout("no response")]
    b = _broker(tmp_path, fake)
    o = run(b.submit(_limit(), NOW))
    assert o.status == OrderStatus.ACCEPTED and b.kis_ref(o.order_id) == ("00950", "0000000001")
    assert sum(1 for p, _ in fake.posts if p == ORDER_CASH_PATH) == 1


def test_unknown_outcome_not_found_is_rejected(tmp_path: Path) -> None:
    fake = FakeKis()
    fake.order_reply = [httpx.ReadTimeout("no response")]
    fake.accept_on_unknown = False
    o = run(_broker(tmp_path, fake).submit(_limit(), NOW))
    assert o.status == OrderStatus.REJECTED and o.reject_reason == "unknown_outcome_not_found"
    assert sum(1 for p, _ in fake.posts if p == ORDER_CASH_PATH) == 1
