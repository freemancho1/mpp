"""KIS 모의투자 주문 접수·취소 시험 (장중 1회).

예: conda run -n ai_dev python scripts/paper_order_test.py [--symbol 005930]

- 모의투자(paper) 모드에서만 돈다. 실전 서버로는 절대 보내지 않는다 (KisBroker 도 paper 가 아니면 만들어지지 않는다)
- 현재가 조회 → 하한가(호가단위 맞춤) 지정가 매수 1주 → 체결 조회 → 취소 → 취소 확인
- 하한가라 사실상 체결되지 않는다. 체결되더라도 모의 계좌 1주다
- KIS 응답 원문을 계좌번호를 가린 뒤 tests/fixtures/kis/paper_order_<날짜>.json 에 저장한다 (브로커 테스트를 실제 모양에 맞추는 용도)
- 정규장 09:00~15:20 에만 실행한다. 같은 APP KEY 를 쓰는 수집기와 동시에 돌리지 않는다
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import httpx

from mps.collect.kis_rest import KisRestClient, load_credentials, load_kis_settings
from mps.common.config import load_costs, load_paths, parse_hhmm
from mps.common.logging import setup_logging
from mps.common.timeutil import now_kst
from mps.execution.kis_broker import KisBroker
from mps.execution.orders import Order, OrderStatus

PRICE_PATH = "/uapi/domestic-stock/v1/quotations/inquire-price"
PRICE_TR_ID = "FHKST01010100"
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "kis"
WINDOW = (parse_hhmm("09:00"), parse_hhmm("15:20"))
CANCEL_CHECKS = 5


def _mask(value: Any, secrets: set[str]) -> Any:
    """응답 안의 계좌번호 등 민감 값을 가린다."""
    if isinstance(value, dict):
        # 계좌 필드는 값과 상관없이 가린다
        return {key: ("***" if key.upper() in ("CANO", "ACNT_PRDT_CD") else _mask(item, secrets))
                for key, item in value.items()}
    if isinstance(value, list):
        return [_mask(item, secrets) for item in value]
    if isinstance(value, str):
        # 문자열 안에 계좌번호·키가 섞여 있어도 가린다
        for secret in secrets:
            value = value.replace(secret, "***")
    return value


async def run(broker: KisBroker, client: KisRestClient, symbol: str, log: Any) -> Order:
    price = (await asyncio.to_thread(client.get, PRICE_PATH, PRICE_TR_ID,
                                     {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": symbol})).body["output"]
    base, kis_lower, last = int(price["stck_sdpr"]), int(price["stck_llam"]), int(price["stck_prpr"])
    broker.set_reference(symbol, base)
    lower, upper = broker.limits(symbol)
    log.info("%s 현재가 %d, 기준가 %d, 하한가 계산 %d / KIS %d, 상한가 %d", symbol, last, base, lower, kis_lower, upper)
    if lower != kis_lower:
        log.warning("계산한 하한가와 KIS 하한가가 다르다 (호가단위·제한폭 설정 확인 필요). KIS 값을 쓴다")
        lower = kis_lower

    order = Order(symbol, "buy", 1, "limit", now_kst(), limit_price=lower, tag="paper_order_test")
    await broker.submit(order, now_kst())
    log.info("접수 결과: %s %s ref=%s", order.status.value, order.reject_reason, broker.kis_ref(order.order_id))
    if order.status != OrderStatus.ACCEPTED:
        return order
    await asyncio.sleep(2)
    await broker.poll()
    log.info("취소 전 상태: %s, 체결 %d", order.status.value, order.filled_qty)

    await broker.cancel(order.order_id, now_kst())
    for _ in range(CANCEL_CHECKS):
        if order.is_terminal:
            break
        await asyncio.sleep(2)
        await broker.poll()
    log.info("최종 상태: %s, 체결 %d", order.status.value, order.filled_qty)
    return order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="005930")
    args = ap.parse_args()

    log = setup_logging("paper_order_test", load_paths()["logs"])
    settings = load_kis_settings()
    if settings.mode != "paper":
        sys.exit(f"모의투자(paper)에서만 실행한다 (mode={settings.mode})")
    now = now_kst()
    if now.weekday() >= 5 or not WINDOW[0] <= now.time() <= WINDOW[1]:
        sys.exit("정규장 09:00~15:20 에만 실행한다")

    creds = load_credentials()
    captured: list[dict[str, Any]] = []

    def record(response: httpx.Response) -> None:
        if response.request.url.path.startswith("/oauth2"):
            return
        response.read()
        try:
            body = response.json()
        except ValueError:
            body = {"_text": response.text[:500]}
        captured.append({"method": response.request.method, "path": response.request.url.path,
                         "tr_id": response.request.headers.get("tr_id", ""), "status": response.status_code,
                         "tr_cont": response.headers.get("tr_cont", ""), "body": body})

    http = httpx.Client(base_url=settings.rest_url, timeout=settings.timeout_seconds,
                        event_hooks={"response": [record]})
    started = time.monotonic()
    with KisRestClient(settings, creds, http=http) as client:
        broker = KisBroker(client, load_costs())
        order = asyncio.run(run(broker, client, args.symbol, log))

    secrets = {secret for secret in (creds.account_no, creds.app_key, creds.app_secret) if secret}
    fixture_path = FIXTURE_DIR / f"paper_order_{now.date():%Y%m%d}.json"
    fixture_path.write_text(json.dumps(_mask(captured, secrets), ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("응답 %d건 저장: %s (%.1f초)", len(captured), fixture_path, time.monotonic() - started)
    if order.status != OrderStatus.CANCELED:
        sys.exit(f"취소로 끝나지 않았다: {order.status.value} (모의 계좌 주문을 HTS/앱에서 확인)")


if __name__ == "__main__":
    main()
