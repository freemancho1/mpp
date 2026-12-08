"""KIS REST 클라이언트 테스트. 실제 KIS 는 부르지 않고 httpx.MockTransport 로 응답을 흉내 낸다."""

from __future__ import annotations

import dataclasses
import re
import stat
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from mps.kis.rest import (
    KisApiError,
    KisCallsDisabledError,
    KisCredentials,
    KisOrderUnknownError,
    KisRateLimitError,
    KisReadOnlyError,
    KisRestClient,
    RateLimiter,
    TokenStore,
    load_credentials,
    load_kis_settings,
    load_quote_credentials,
    load_quote_settings,
    read_env_file,
)
from mps.common.config import ConfigError

APP_KEY = "PSTESTKEY0000000000000000000000000001"
APP_SECRET = "SECRET" * 30
CREDS = KisCredentials(app_key=APP_KEY, app_secret=APP_SECRET, account_no="50123456", account_product_code="01")
PRICE_PATH = "/uapi/domestic-stock/v1/quotations/inquire-price"
OK_BODY = {"rt_cd": "0", "msg_cd": "MCA00000", "msg1": "정상처리 되었습니다.", "output": {"stck_prpr": "224000"}}


class FakeTime:
    """clock/monotonic/sleep 을 하나의 가상 시계로 묶는다."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _token_response(expires_in: int = 86400) -> httpx.Response:
    return httpx.Response(200, json={"access_token": "TOKEN-A", "token_type": "Bearer", "expires_in": expires_in,
                                     "access_token_token_expired": "2027-01-16 10:00:00"})


def _client(tmp_path: Path, handler: Callable[[httpx.Request], httpx.Response], ft: FakeTime | None = None,
            allowed_get_tr_ids: frozenset[str] | None = None, **overrides: object) -> KisRestClient:
    # 테스트는 가짜 서버만 부르므로 저장소 설정(calls_enabled)과 관계없이 켠다
    settings = dataclasses.replace(load_kis_settings(), token_cache_dir=tmp_path / "tok", calls_enabled=True,
                                   **overrides)
    ft = ft or FakeTime()
    http = httpx.Client(base_url=settings.rest_url, transport=httpx.MockTransport(handler))
    return KisRestClient(settings, CREDS, http=http, clock=ft.clock, sleep=ft.sleep, monotonic=ft.clock,
                         allowed_get_tr_ids=allowed_get_tr_ids)


class Router:
    """경로별 응답 순서를 정해 두고 받은 요청을 기록한다."""

    def __init__(self, routes: dict[str, list[httpx.Response]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.routes[request.url.path]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def count(self, path: str) -> int:
        return sum(1 for r in self.requests if r.url.path == path)


# ----- 설정·자격 증명 -----

def test_settings_default_to_paper_server() -> None:
    s = load_kis_settings()
    assert s.mode == "paper"
    assert s.rest_url.startswith("https://openapivts.")


def test_settings_follow_trading_mode(tmp_path: Path) -> None:
    """.env 의 TRADING_MODE 에 맞는 서버를 고르고, 알 수 없는 값은 거부한다."""
    env = tmp_path / ".env"
    env.write_text("TRADING_MODE=LIVE\n", encoding="utf-8")
    live = load_kis_settings(env_file=env, environ={})
    assert live.mode == "live"
    assert not live.rest_url.startswith("https://openapivts.")   # 실전 서버 주소를 고르는지만 본다 (호출 없음)
    env.write_text("TRADING_MODE=weird\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_kis_settings(env_file=env, environ={})


def test_client_refused_unless_calls_enabled(config_dir: Path) -> None:
    """APP KEY 를 한 저장소만 쓰도록 calls_enabled 가 true 가 아니면 클라이언트를 만들 수 없다."""
    kis_yaml = config_dir / "kis.yaml"
    text = kis_yaml.read_text(encoding="utf-8")
    for value in ("false", '"true"'):
        kis_yaml.write_text(re.sub(r"^calls_enabled: .*$", f"calls_enabled: {value}", text, flags=re.M),
                            encoding="utf-8")
        with pytest.raises(KisCallsDisabledError):
            KisRestClient(load_kis_settings(config_dir), CREDS)
    kis_yaml.write_text(re.sub(r"^calls_enabled: .*$", "calls_enabled: true", text, flags=re.M), encoding="utf-8")
    assert load_kis_settings(config_dir).calls_enabled is True


def test_env_file_strips_whitespace_and_quotes(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"# 주석\nKIS_APP_KEY={APP_KEY} \nKIS_APP_SECRET=\"{APP_SECRET}\"\n"
                   "KIS_ACCOUNT_NO=50123456\nKIS_ACCOUNT_PRODUCT_CODE=01\n\n", encoding="utf-8")
    assert read_env_file(env)["KIS_APP_KEY"] == APP_KEY
    creds = load_credentials(env, environ={})
    assert creds == CREDS


def test_environ_overrides_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(f"KIS_APP_KEY=old\nKIS_APP_SECRET={APP_SECRET}\n", encoding="utf-8")
    creds = load_credentials(env, environ={"KIS_APP_KEY": APP_KEY, "KIS_APP_SECRET": " "})
    assert creds.app_key == APP_KEY and creds.app_secret == APP_SECRET


@pytest.mark.parametrize("text", [
    "KIS_APP_KEY=\nKIS_APP_SECRET=x\n",
    "KIS_APP_KEY=k\nKIS_APP_SECRET=x\nKIS_ACCOUNT_NO=5012345\n",
    "KIS_APP_KEY=k\nKIS_APP_SECRET=x\nKIS_ACCOUNT_NO=50123456\nKIS_ACCOUNT_PRODUCT_CODE=1\n",
])
def test_invalid_credentials_rejected(tmp_path: Path, text: str) -> None:
    env = tmp_path / ".env"
    env.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_credentials(env, environ={})


def test_secrets_never_in_repr() -> None:
    text = repr(CREDS)
    assert APP_KEY not in text and APP_SECRET not in text and "50123456" not in text


# ----- 호출 제한 -----

def test_rate_limiter_spaces_calls() -> None:
    ft = FakeTime(0.0)
    limiter = RateLimiter(2.0, clock=ft.clock, sleep=ft.sleep)
    times = []
    for _ in range(5):
        limiter.acquire()
        times.append(ft.now)
    assert times == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_rate_limiter_does_not_burst_after_idle() -> None:
    ft = FakeTime(0.0)
    limiter = RateLimiter(2.0, clock=ft.clock, sleep=ft.sleep)
    limiter.acquire()
    ft.now = 10.0  # 오래 쉬어도 몰아서 보내지 않는다
    limiter.acquire()
    assert limiter.acquire() == pytest.approx(0.5)


# ----- 토큰 -----

def test_token_issued_once_and_cached_with_private_permissions(tmp_path: Path) -> None:
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    client = _client(tmp_path, router)
    client.get(PRICE_PATH, "FHKST01010100", {"FID_INPUT_ISCD": "005930"})
    client.get(PRICE_PATH, "FHKST01010100", {"FID_INPUT_ISCD": "005930"})
    assert router.count("/oauth2/tokenP") == 1

    store = TokenStore(tmp_path / "tok", "paper", APP_KEY)
    assert store.path.is_file()
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert APP_KEY not in store.path.name

    # 새 클라이언트(다음 실행)도 파일 캐시를 다시 쓴다
    router2 = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    _client(tmp_path, router2).get(PRICE_PATH, "FHKST01010100", {})
    assert router2.count("/oauth2/tokenP") == 0


def test_token_cache_depends_on_app_key(tmp_path: Path) -> None:
    a = TokenStore(tmp_path, "paper", APP_KEY)
    b = TokenStore(tmp_path, "paper", APP_KEY[:-1] + "2")
    c = TokenStore(tmp_path, "live", APP_KEY)
    assert len({a.path, b.path, c.path}) == 3


def test_token_reissued_near_expiry(tmp_path: Path) -> None:
    ft = FakeTime()
    router = Router({"/oauth2/tokenP": [_token_response(expires_in=86400)],
                     PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    client = _client(tmp_path, router, ft)
    client.get(PRICE_PATH, "FHKST01010100", {})
    ft.now += 86400 - 1800  # 만료 30분 전 (갱신 여유 1시간보다 적다)
    client.get(PRICE_PATH, "FHKST01010100", {})
    assert router.count("/oauth2/tokenP") == 2


def test_token_issue_limit_waits_then_retries(tmp_path: Path) -> None:
    ft = FakeTime()
    limited = httpx.Response(403, json={"error_code": "EGW00133", "error_description": "접근토큰 발급 잠시 후 다시 시도"})
    router = Router({"/oauth2/tokenP": [limited, _token_response()], PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    _client(tmp_path, router, ft).get(PRICE_PATH, "FHKST01010100", {})
    assert router.count("/oauth2/tokenP") == 2
    assert 65 in ft.sleeps


def test_invalid_app_key_raises_without_leaking_secret(tmp_path: Path) -> None:
    bad = httpx.Response(403, json={"error_code": "EGW00103", "error_description": "유효하지 않은 AppKey입니다."})
    router = Router({"/oauth2/tokenP": [bad]})
    with pytest.raises(KisApiError) as e:
        _client(tmp_path, router).get(PRICE_PATH, "FHKST01010100", {})
    assert e.value.code == "EGW00103"
    assert APP_KEY not in str(e.value) and APP_SECRET not in str(e.value)
    assert router.count("/oauth2/tokenP") == 1


def test_rejected_token_is_reissued_once(tmp_path: Path) -> None:
    expired = httpx.Response(500, json={"rt_cd": "1", "msg_cd": "EGW00123", "msg1": "기간이 만료된 token 입니다."})
    router = Router({"/oauth2/tokenP": [_token_response()],
                     PRICE_PATH: [expired, httpx.Response(200, json=OK_BODY)]})
    resp = _client(tmp_path, router).get(PRICE_PATH, "FHKST01010100", {})
    assert resp.body["output"]["stck_prpr"] == "224000"
    assert router.count("/oauth2/tokenP") == 2


# ----- 조회·재시도 -----

def test_get_sends_required_headers(tmp_path: Path) -> None:
    router = Router({"/oauth2/tokenP": [_token_response()],
                     PRICE_PATH: [httpx.Response(200, json=OK_BODY, headers={"tr_cont": "M"})]})
    resp = _client(tmp_path, router).get(PRICE_PATH, "FHKST01010100", {"FID_INPUT_ISCD": "005930"})
    req = [r for r in router.requests if r.url.path == PRICE_PATH][0]
    assert req.headers["tr_id"] == "FHKST01010100"
    assert req.headers["authorization"] == "Bearer TOKEN-A"
    assert req.headers["custtype"] == "P"
    assert req.headers["appkey"] == APP_KEY
    assert req.url.params["FID_INPUT_ISCD"] == "005930"
    assert req.url.host == "openapivts.koreainvestment.com"
    assert resp.tr_cont == "M"


def test_rate_limit_retried_with_backoff(tmp_path: Path) -> None:
    ft = FakeTime()
    limited = httpx.Response(500, json={"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수를 초과하였습니다."})
    router = Router({"/oauth2/tokenP": [_token_response()],
                     PRICE_PATH: [limited, limited, httpx.Response(200, json=OK_BODY)]})
    _client(tmp_path, router, ft).get(PRICE_PATH, "FHKST01010100", {})
    assert router.count(PRICE_PATH) == 3
    assert 1.0 in ft.sleeps and 2.0 in ft.sleeps


def test_rate_limit_exhausted_raises_rate_limit_error(tmp_path: Path) -> None:
    ft = FakeTime()
    limited = httpx.Response(500, json={"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수를 초과하였습니다."})
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [limited]})
    with pytest.raises(KisRateLimitError):
        _client(tmp_path, router, ft, max_retries=3).get(PRICE_PATH, "FHKST01010100", {})
    assert router.count(PRICE_PATH) == 4
    assert max(ft.sleeps) <= 30.0


def test_definitive_error_not_retried(tmp_path: Path) -> None:
    # 실전 키로 모의 서버 계좌 조회를 했을 때 실제로 받은 응답 형태
    wrong = httpx.Response(500, json={"rt_cd": "1", "msg_cd": "EGW02007", "msg1": "해당 앱키는 모의투자용 앱키가 아닙니다."})
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [wrong]})
    with pytest.raises(KisApiError) as e:
        _client(tmp_path, router).get(PRICE_PATH, "VTTC8434R", {})
    assert e.value.code == "EGW02007"
    assert router.count(PRICE_PATH) == 1


def test_business_error_with_http_200_raises(tmp_path: Path) -> None:
    body = {"rt_cd": "1", "msg_cd": "APBK0013", "msg1": "조회할 자료가 없습니다."}
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [httpx.Response(200, json=body)]})
    with pytest.raises(KisApiError) as e:
        _client(tmp_path, router).get(PRICE_PATH, "FHKST01010100", {})
    assert e.value.code == "APBK0013"
    assert router.count(PRICE_PATH) == 1


def test_network_error_retried(tmp_path: Path) -> None:
    ft = FakeTime()
    state = {"fails": 2}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        if state["fails"]:
            state["fails"] -= 1
            raise httpx.ConnectError("tethering dropped")
        return httpx.Response(200, json=OK_BODY)

    resp = _client(tmp_path, handler, ft).get(PRICE_PATH, "FHKST01010100", {})
    assert resp.body["rt_cd"] == "0"
    assert ft.sleeps.count(1.0) >= 1 and 2.0 in ft.sleeps


def test_network_error_exhausted_raises(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        raise httpx.ConnectError("down")

    with pytest.raises(KisApiError) as e:
        _client(tmp_path, handler, max_retries=2).get(PRICE_PATH, "FHKST01010100", {})
    assert e.value.status is None and e.value.code == "network"


def test_all_calls_go_through_rate_limiter(tmp_path: Path) -> None:
    ft = FakeTime()
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    client = _client(tmp_path, router, ft, requests_per_second=2.0)
    start = ft.now
    for _ in range(4):
        client.get(PRICE_PATH, "FHKST01010100", {})
    # 토큰 1 + 조회 4 = 5번 호출 → 최소 2초 간격 누적
    assert client.calls == 5
    assert ft.now - start == pytest.approx(2.0)


def test_approval_key(tmp_path: Path) -> None:
    router = Router({"/oauth2/Approval": [httpx.Response(200, json={"approval_key": "WS-KEY"})]})
    client = _client(tmp_path, router)
    assert client.approval_key() == "WS-KEY"
    sent = router.requests[0].read().decode()
    assert '"secretkey"' in sent


ORDER_PATH = "/uapi/domestic-stock/v1/trading/order-cash"
ORDER_OK = {"rt_cd": "0", "msg_cd": "40600000", "msg1": "모의투자 매수주문이 완료 되었습니다.",
            "output": {"KRX_FWDG_ORD_ORGNO": "00950", "ODNO": "0000012345", "ORD_TMD": "091502"}}


def test_post_sends_json_body(tmp_path: Path) -> None:
    router = Router({"/oauth2/tokenP": [_token_response()], ORDER_PATH: [httpx.Response(200, json=ORDER_OK)]})
    resp = _client(tmp_path, router).post(ORDER_PATH, "VTTC0012U", {"PDNO": "005930", "ORD_QTY": "1"})
    req = [r for r in router.requests if r.url.path == ORDER_PATH][0]
    assert req.method == "POST" and req.headers["tr_id"] == "VTTC0012U"
    assert b'"PDNO": "005930"' in req.content or b'"PDNO":"005930"' in req.content
    assert resp.body["output"]["ODNO"] == "0000012345"


def test_post_retries_rate_limit_because_server_did_not_process(tmp_path: Path) -> None:
    limited = httpx.Response(500, json={"rt_cd": "1", "msg_cd": "EGW00201", "msg1": "초당 거래건수를 초과하였습니다."})
    router = Router({"/oauth2/tokenP": [_token_response()],
                     ORDER_PATH: [limited, httpx.Response(200, json=ORDER_OK)]})
    _client(tmp_path, router).post(ORDER_PATH, "VTTC0012U", {})
    assert router.count(ORDER_PATH) == 2


def test_post_retries_connect_error_because_request_was_not_sent(tmp_path: Path) -> None:
    state = {"fails": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        if state["fails"]:
            state["fails"] -= 1
            raise httpx.ConnectError("tethering dropped")
        return httpx.Response(200, json=ORDER_OK)

    assert _client(tmp_path, handler).post(ORDER_PATH, "VTTC0012U", {}).body["rt_cd"] == "0"


@pytest.mark.parametrize("failure", ["timeout", "5xx"])
def test_post_never_resends_when_outcome_unknown(tmp_path: Path, failure: str) -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        sent.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("no response")
        return httpx.Response(502, text="bad gateway")

    with pytest.raises(KisOrderUnknownError):
        _client(tmp_path, handler).post(ORDER_PATH, "VTTC0012U", {})
    assert len(sent) == 1  # 중복 주문 방지


def test_post_business_reject_not_retried(tmp_path: Path) -> None:
    body = {"rt_cd": "1", "msg_cd": "40310000", "msg1": "모의투자 주문가능금액을 초과 했습니다"}
    router = Router({"/oauth2/tokenP": [_token_response()], ORDER_PATH: [httpx.Response(200, json=body)]})
    with pytest.raises(KisApiError) as e:
        _client(tmp_path, router).post(ORDER_PATH, "VTTC0012U", {})
    assert not isinstance(e.value, KisOrderUnknownError) and router.count(ORDER_PATH) == 1


def test_network_error_during_token_issue_is_kis_api_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Name or service not known")

    client = _client(tmp_path, handler)
    with pytest.raises(KisApiError) as e:
        client.get(PRICE_PATH, "FHKST01010100", {})
    assert e.value.code == "network"
    with pytest.raises(KisApiError) as e2:
        client.approval_key()
    assert e2.value.code == "network"


# ----- 시세 서버 (조회 전용, 2026-12-08 결정) -----

QUOTE_TR = "FHKST03010100"
ORDER_PATH = "/uapi/domestic-stock/v1/trading/order-cash"


def test_quote_settings_follow_quote_server_not_trading_mode(tmp_path: Path) -> None:
    """시세 서버는 QUOTE_SERVER 로 고르고, 서버별 호출 한도를 쓴다. 주문 서버 설정은 그대로 모의다."""
    env = tmp_path / ".env"
    env.write_text("TRADING_MODE=PAPER\nQUOTE_SERVER=LIVE\n", encoding="utf-8")
    quote = load_quote_settings(env_file=env, environ={})
    trading = load_kis_settings(env_file=env, environ={})
    assert quote.mode == "live" and not quote.rest_url.startswith("https://openapivts.")
    assert trading.mode == "paper" and trading.rest_url.startswith("https://openapivts.")
    assert quote.requests_per_second > trading.requests_per_second
    assert load_quote_settings().mode == "paper"                         # .env 없으면 모의


def test_quote_credentials_never_carry_account(tmp_path: Path) -> None:
    """시세 키에는 계좌가 없다. live 는 KIS_QUOTE_* 를, paper 는 기존 모의 키를 읽는다."""
    env = tmp_path / ".env"
    env.write_text(f"KIS_APP_KEY=PAPERKEY\nKIS_APP_SECRET=PAPERSECRET\nKIS_ACCOUNT_NO=50123456\n"
                   f"KIS_ACCOUNT_PRODUCT_CODE=01\nKIS_QUOTE_APP_KEY={APP_KEY}\nKIS_QUOTE_APP_SECRET={APP_SECRET}\n",
                   encoding="utf-8")
    live = load_quote_credentials("live", env, environ={})
    assert (live.app_key, live.app_secret, live.account_no, live.account_product_code) == (APP_KEY, APP_SECRET, "", "")
    paper = load_quote_credentials("paper", env, environ={})
    assert (paper.app_key, paper.account_no) == ("PAPERKEY", "")
    assert APP_KEY not in repr(live) and APP_SECRET not in repr(live)


def test_live_quote_credentials_required(tmp_path: Path) -> None:
    """QUOTE_SERVER=LIVE 인데 시세 키가 없으면 모의 키로 대신하지 않고 멈춘다."""
    env = tmp_path / ".env"
    env.write_text("KIS_APP_KEY=PAPERKEY\nKIS_APP_SECRET=PAPERSECRET\n", encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        load_quote_credentials("live", env, environ={})
    assert "PAPERKEY" not in str(info.value)


def test_live_client_requires_read_only(tmp_path: Path) -> None:
    """실전 서버 클라이언트는 허용 목록 없이 만들 수 없다 (주문이 실전 계좌로 나갈 길을 막는다)."""
    router = Router({"/oauth2/tokenP": [_token_response()]})
    with pytest.raises(KisReadOnlyError):
        _client(tmp_path, router, mode="live")
    assert router.requests == []
    assert _client(tmp_path, router, mode="live", allowed_get_tr_ids=frozenset({QUOTE_TR})).read_only


@pytest.mark.parametrize("call", ["post", "other_get", "approval"])
def test_read_only_client_blocks_before_sending(tmp_path: Path, call: str) -> None:
    """조회 전용 클라이언트는 주문·접속키·목록 밖 조회를 HTTP 를 하나도 보내기 전에 막는다 (토큰 발급도 없음)."""
    router = Router({"/oauth2/tokenP": [_token_response()], ORDER_PATH: [httpx.Response(200, json=OK_BODY)],
                     PRICE_PATH: [httpx.Response(200, json=OK_BODY)],
                     "/oauth2/Approval": [httpx.Response(200, json={"approval_key": "K"})]})
    client = _client(tmp_path, router, mode="live", allowed_get_tr_ids=frozenset({QUOTE_TR}))
    with pytest.raises(KisReadOnlyError):
        if call == "post":
            client.post(ORDER_PATH, QUOTE_TR, {"PDNO": "005930"})        # 허용 TR 이어도 POST 는 안 된다
        elif call == "other_get":
            client.get(PRICE_PATH, "FHKST01010100", {})
        else:
            client.approval_key()
    assert router.requests == [] and client.calls == 0


def test_read_only_client_allows_listed_get(tmp_path: Path) -> None:
    router = Router({"/oauth2/tokenP": [_token_response()], PRICE_PATH: [httpx.Response(200, json=OK_BODY)]})
    client = _client(tmp_path, router, mode="live", allowed_get_tr_ids=frozenset({QUOTE_TR}))
    assert client.get(PRICE_PATH, QUOTE_TR, {}).body["rt_cd"] == "0"
    assert router.count(PRICE_PATH) == 1


def test_read_only_error_is_not_kis_api_error() -> None:
    """수집 단계가 KisApiError 를 종목 오류로 삼키고 계속 도는 일이 없게 다른 계열로 둔다."""
    assert not issubclass(KisReadOnlyError, KisApiError)
