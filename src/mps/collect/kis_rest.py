"""KIS Open API REST 클라이언트 (동기).

- 접근 토큰 발급과 파일 캐시, 호출 제한(APP KEY 하나당 하나), 재시도(지수 백오프)를 한곳에서 처리한다
- 동기 클라이언트다. 실시간 엔진에서는 이벤트 루프 밖(asyncio.to_thread)에서만 부른다
- 주문(POST)은 서버가 처리했을 수 있는 실패를 다시 보내지 않는다 (중복 주문 방지, KisOrderUnknownError)
- 접속 서버는 trading_mode.yaml 의 mode 로 정한다 (기본 paper = 모의투자 서버)
- 키·토큰 값은 로그·예외 메시지·repr 에 남기지 않는다
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from mps.common.config import DEFAULT_CONFIG_DIR, ConfigError, load_trading_mode, read_config

log = logging.getLogger(__name__)

# 저장소 루트의 .env (Git 제외)
DEFAULT_ENV_FILE: Path = DEFAULT_CONFIG_DIR.parent / ".env"

ENV_APP_KEY: str = "KIS_APP_KEY"
ENV_APP_SECRET: str = "KIS_APP_SECRET"
ENV_ACCOUNT_NO: str = "KIS_ACCOUNT_NO"
ENV_ACCOUNT_PRODUCT_CODE: str = "KIS_ACCOUNT_PRODUCT_CODE"

# KIS 게이트웨이 응답 코드
RATE_LIMIT_CODE: str = "EGW00201"  # 초당 거래건수 초과
TOKEN_INVALID_CODES: frozenset[str] = frozenset({"EGW00121", "EGW00123"})  # 유효하지 않은 토큰, 만료된 토큰
TOKEN_ISSUE_LIMIT_CODE: str = "EGW00133"  # 접근토큰 발급 잦음 (1분당 1회)


class KisApiError(RuntimeError):
    """KIS 가 오류로 응답했거나 재시도 후에도 호출에 실패했을 때 발생한다.

    status: HTTP 상태 코드 (네트워크 오류면 None), code: KIS msg_cd/error_code, tr_id: 거래 ID
    """

    def __init__(self, status: int | None, code: str, message: str, tr_id: str) -> None:
        super().__init__(f"KIS 오류 tr_id={tr_id} http={status} code={code}: {message}")
        self.status = status
        self.code = code
        self.tr_id = tr_id


class KisRateLimitError(KisApiError):
    """호출 한도 초과(EGW00201)가 재시도 후에도 계속될 때 발생한다. 수집은 멈추고 나중에 이어 받는다."""


class KisOrderUnknownError(KisApiError):
    """주문 요청을 보냈지만 결과를 모를 때 (응답 시간 초과, 코드 없는 5xx 등). 다시 보내지 말고 주문 조회로 확인한다."""


@dataclass(frozen=True)
class KisCredentials:
    """KIS 접속 정보. 계좌 항목은 시세 조회만 할 때 비어 있어도 된다."""

    app_key: str = field(repr=False)
    app_secret: str = field(repr=False)
    account_no: str = field(default="", repr=False)
    account_product_code: str = ""


@dataclass(frozen=True)
class KisSettings:
    """config/kis.yaml + trading_mode.yaml. 시간 단위는 초."""

    mode: str
    rest_url: str
    ws_url: str
    requests_per_second: float
    timeout_seconds: float
    max_retries: int
    backoff_base_seconds: float
    backoff_max_seconds: float
    token_cache_dir: Path
    refresh_margin_seconds: float
    issue_retry_wait_seconds: float


@dataclass(frozen=True)
class KisResponse:
    """성공 응답. body: JSON 본문, tr_cont: 연속 조회 헤더 ("M"/"F" 이면 다음 페이지 있음)."""

    body: dict[str, Any]
    tr_cont: str = ""


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE 형식 파일을 읽는다. 주석·빈 줄은 건너뛰고, 값의 앞뒤 공백과 감싼 따옴표를 뗀다.

    파일이 없으면 빈 dict. 값을 로그로 남기지 않는다.
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1].strip()
        values[key.strip()] = value
    return values


def load_credentials(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> KisCredentials:
    """KIS 키·계좌를 읽는다.

    입력: env_file (None 이면 저장소 루트 .env), environ (None 이면 os.environ. 비어 있지 않은 값이 .env 보다 우선)
    출력: KisCredentials
    검증: APP KEY·SECRET 필수, 계좌번호는 비었거나 8자리 숫자, 상품코드는 비었거나 2자리 숫자
    """
    values = read_env_file(env_file or DEFAULT_ENV_FILE)
    env = os.environ if environ is None else environ
    for key in (ENV_APP_KEY, ENV_APP_SECRET, ENV_ACCOUNT_NO, ENV_ACCOUNT_PRODUCT_CODE):
        if env.get(key, "").strip():
            values[key] = env[key].strip()

    creds = KisCredentials(
        app_key=values.get(ENV_APP_KEY, ""),
        app_secret=values.get(ENV_APP_SECRET, ""),
        account_no=values.get(ENV_ACCOUNT_NO, ""),
        account_product_code=values.get(ENV_ACCOUNT_PRODUCT_CODE, ""),
    )
    if not creds.app_key or not creds.app_secret:
        raise ConfigError(f"{ENV_APP_KEY}, {ENV_APP_SECRET} 가 비어 있습니다 (.env 확인)")
    if creds.account_no and not (len(creds.account_no) == 8 and creds.account_no.isdigit()):
        raise ConfigError(f"{ENV_ACCOUNT_NO} 는 계좌번호 앞 8자리 숫자여야 합니다")
    if creds.account_product_code and not (
        len(creds.account_product_code) == 2 and creds.account_product_code.isdigit()
    ):
        raise ConfigError(f"{ENV_ACCOUNT_PRODUCT_CODE} 는 2자리 숫자여야 합니다")
    return creds


def load_kis_settings(config_dir: Path | None = None) -> KisSettings:
    """config/kis.yaml 을 읽고 trading_mode 에 맞는 서버를 고른다.

    출력: KisSettings. mode 는 load_trading_mode 결과 (기본 paper)
    검증: 해당 mode 의 서버 주소 존재, 호출 한도·재시도 값은 양수
    """
    mode = load_trading_mode(config_dir)
    data = read_config("kis.yaml", config_dir)
    try:
        server = data["servers"][mode]
        rest, token = data["rest"], data["token"]
        settings = KisSettings(
            mode=mode,
            rest_url=str(server["rest"]),
            ws_url=str(server["ws"]),
            requests_per_second=float(rest["requests_per_second"]),
            timeout_seconds=float(rest["timeout_seconds"]),
            max_retries=int(rest["max_retries"]),
            backoff_base_seconds=float(rest["backoff_base_seconds"]),
            backoff_max_seconds=float(rest["backoff_max_seconds"]),
            token_cache_dir=Path(str(token["cache_dir"])).expanduser(),
            refresh_margin_seconds=float(token["refresh_margin_seconds"]),
            issue_retry_wait_seconds=float(token["issue_retry_wait_seconds"]),
        )
    except KeyError as e:
        raise ConfigError(f"kis.yaml 에 필수 항목이 없습니다: {e}") from e
    if not settings.rest_url.startswith("https://"):
        raise ConfigError(f"REST 주소는 https 여야 합니다: {settings.rest_url}")
    if settings.requests_per_second <= 0 or settings.timeout_seconds <= 0:
        raise ConfigError("requests_per_second, timeout_seconds 는 양수여야 합니다")
    if settings.max_retries < 0 or settings.backoff_base_seconds < 0 or settings.backoff_max_seconds < 0:
        raise ConfigError("재시도 설정은 0 이상이어야 합니다")
    return settings


class RateLimiter:
    """호출 간격 제한기. 초당 rate 번을 넘지 않게 호출 사이를 1/rate 초 이상 벌린다 (몰아 보내지 않는다).

    clock/sleep 은 테스트에서 바꿔 끼운다. 단위: 초.
    """

    def __init__(self, rate: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if rate <= 0:
            raise ValueError(f"rate 는 양수여야 합니다: {rate}")
        self._interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._next: float | None = None

    def acquire(self) -> float:
        """다음 호출 차례까지 기다린다. 출력: 기다린 시간(초)."""
        now = self._clock()
        wait = 0.0 if self._next is None else max(0.0, self._next - now)
        if wait > 0:
            self._sleep(wait)
        self._next = max(now, self._next or now) + self._interval
        return wait


class TokenStore:
    """접근 토큰 파일 캐시. 파일 이름에 mode 와 APP KEY 해시를 넣어 키가 바뀌면 캐시를 쓰지 않는다.

    파일 권한은 600, 폴더는 700 으로 만든다. expires_at 은 UNIX epoch 초.
    """

    def __init__(self, cache_dir: Path, mode: str, app_key: str) -> None:
        digest = hashlib.sha256(app_key.encode()).hexdigest()[:12]
        self.path = cache_dir / f"token-{mode}-{digest}.json"

    def load(self) -> tuple[str, float] | None:
        """(토큰, 만료 시각) 또는 None (파일 없음·손상)."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return str(data["access_token"]), float(data["expires_at"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def save(self, token: str, expires_at: float) -> None:
        """임시 파일에 600 권한으로 쓴 뒤 교체한다."""
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"access_token": token, "expires_at": expires_at}, f)
        os.replace(tmp, self.path)

    def clear(self) -> None:
        """캐시를 무효로 만든다 (서버가 토큰을 거부했을 때)."""
        self.path.unlink(missing_ok=True)


def _json(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class KisRestClient:
    """KIS REST 호출 창구. 모든 호출이 하나의 RateLimiter 를 거친다.

    입력: settings, credentials, http (None 이면 settings.rest_url 로 httpx.Client 생성. 테스트는 MockTransport 주입),
          clock (epoch 초, 토큰 만료 판단), sleep, monotonic (호출 간격)
    calls: 실제로 보낸 HTTP 요청 수 (토큰 발급 포함)
    """

    def __init__(self, settings: KisSettings, credentials: KisCredentials, http: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self.settings = settings
        self._creds = credentials
        self._http = http or httpx.Client(base_url=settings.rest_url, timeout=settings.timeout_seconds)
        self._clock = clock
        self._sleep = sleep
        self._limiter = RateLimiter(settings.requests_per_second, monotonic, sleep)
        self._store = TokenStore(settings.token_cache_dir, settings.mode, credentials.app_key)
        self._token: str | None = None
        self._expires_at = 0.0
        self.calls = 0

    def __enter__(self) -> KisRestClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    @property
    def credentials(self) -> KisCredentials:
        return self._creds

    # ----- 토큰 -----

    def _fresh(self, expires_at: float) -> bool:
        return expires_at - self._clock() > self.settings.refresh_margin_seconds

    def access_token(self) -> str:
        """유효한 접근 토큰. 메모리 → 파일 캐시 → 새 발급 순서로 찾는다."""
        if self._token and self._fresh(self._expires_at):
            return self._token
        cached = self._store.load()
        if cached and self._fresh(cached[1]):
            self._token, self._expires_at = cached
            return self._token
        return self._issue_token()

    def _issue_token(self) -> str:
        payload = {"grant_type": "client_credentials", "appkey": self._creds.app_key,
                   "appsecret": self._creds.app_secret}
        for attempt in range(2):
            r = self._post_auth("/oauth2/tokenP", payload, "tokenP")
            body = _json(r)
            if r.status_code == 200 and body.get("access_token"):
                self._token = str(body["access_token"])
                self._expires_at = self._clock() + float(body.get("expires_in", 86400))
                self._store.save(self._token, self._expires_at)
                log.info("KIS 접근 토큰 발급 (mode=%s, 만료 %s)", self.settings.mode,
                         body.get("access_token_token_expired", "?"))
                return self._token
            code = str(body.get("error_code") or body.get("msg_cd") or "")
            message = str(body.get("error_description") or body.get("msg1") or "")
            if code == TOKEN_ISSUE_LIMIT_CODE and attempt == 0:
                log.warning("토큰 발급 제한, %.0f초 후 재시도", self.settings.issue_retry_wait_seconds)
                self._sleep(self.settings.issue_retry_wait_seconds)
                continue
            raise KisApiError(r.status_code, code, message, "tokenP")
        raise AssertionError("unreachable")

    def _post_auth(self, path: str, payload: Mapping[str, str], name: str) -> httpx.Response:
        """인증용 POST 1회. 네트워크 오류는 KisApiError(code="network") 로 바꿔 올린다.

        2026-10-22: 테더링이 끊긴 상태에서 토큰을 새로 발급하다 httpx 예외가 그대로 올라가
        --keep-going 재시도 고리(KisApiError 만 잡음)를 벗어나 백필이 죽었다.
        """
        self._limiter.acquire()
        self.calls += 1
        try:
            return self._http.post(path, json=dict(payload))
        except httpx.TransportError as e:
            raise KisApiError(None, "network", type(e).__name__, name) from e

    def _invalidate_token(self) -> None:
        self._token, self._expires_at = None, 0.0
        self._store.clear()

    def approval_key(self) -> str:
        """WebSocket 접속키를 발급한다 (캐시하지 않는다)."""
        r = self._post_auth("/oauth2/Approval", {"grant_type": "client_credentials",
                                                 "appkey": self._creds.app_key,
                                                 "secretkey": self._creds.app_secret}, "Approval")
        body = _json(r)
        if r.status_code != 200 or not body.get("approval_key"):
            raise KisApiError(r.status_code, str(body.get("error_code") or body.get("msg_cd") or ""),
                              str(body.get("error_description") or body.get("msg1") or ""), "Approval")
        return str(body["approval_key"])

    # ----- 조회 -----

    def get(self, path: str, tr_id: str, params: Mapping[str, str], tr_cont: str = "") -> KisResponse:
        """GET 조회. rt_cd == "0" 이면 KisResponse, 아니면 KisApiError.

        재시도: 호출 한도 초과(EGW00201), 게이트웨이 코드 없는 5xx, 네트워크 오류 → 지수 백오프.
        토큰 무효(EGW00121/00123) → 한 번 새로 발급해 다시 보낸다. 그 밖의 오류는 바로 올린다.
        """
        return self._request("GET", path, tr_id, params=params, tr_cont=tr_cont)

    def post(self, path: str, tr_id: str, body: Mapping[str, str]) -> KisResponse:
        """주문 등 상태를 바꾸는 POST. rt_cd == "0" 이면 KisResponse, 아니면 KisApiError.

        서버가 처리하지 않은 것이 확실한 경우만 다시 보낸다: 호출 한도 초과, 연결 실패(요청이 나가지 않음), 토큰 무효 1회.
        보낸 뒤 응답을 못 받았거나 코드 없는 5xx 면 KisOrderUnknownError (재시도 없음).
        """
        return self._request("POST", path, tr_id, body=body)

    def _request(self, method: str, path: str, tr_id: str, params: Mapping[str, str] | None = None,
                 body: Mapping[str, str] | None = None, tr_cont: str = "") -> KisResponse:
        is_post = method == "POST"
        token_retried = False
        attempt = 0
        while True:
            headers = {
                "content-type": "application/json; charset=utf-8",
                "authorization": f"Bearer {self.access_token()}",
                "appkey": self._creds.app_key,
                "appsecret": self._creds.app_secret,
                "tr_id": tr_id,
                "custtype": "P",
            }
            if tr_cont:
                headers["tr_cont"] = tr_cont
            self._limiter.acquire()
            try:
                if is_post:
                    r = self._http.post(path, json=dict(body or {}), headers=headers)
                else:
                    r = self._http.get(path, params=dict(params or {}), headers=headers)
            except httpx.TransportError as e:
                self.calls += 1
                not_sent = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout))
                if is_post and not not_sent:
                    raise KisOrderUnknownError(None, "unknown", type(e).__name__, tr_id) from e
                if attempt >= self.settings.max_retries:
                    raise KisApiError(None, "network", type(e).__name__, tr_id) from e
                self._backoff(attempt, tr_id, type(e).__name__)
                attempt += 1
                continue
            self.calls += 1
            resp = _json(r)
            code = str(resp.get("msg_cd") or "")
            if r.status_code == 200 and resp.get("rt_cd") == "0":
                return KisResponse(body=resp, tr_cont=r.headers.get("tr_cont", ""))
            message = str(resp.get("msg1") or "").strip()
            if code in TOKEN_INVALID_CODES and not token_retried:
                log.warning("접근 토큰 거부 (%s), 새로 발급", code)
                self._invalidate_token()
                token_retried = True
                continue
            server_error = r.status_code >= 500 and not code
            if is_post and server_error:
                raise KisOrderUnknownError(r.status_code, "unknown", message, tr_id)
            retryable = code == RATE_LIMIT_CODE or server_error
            if not retryable:
                raise KisApiError(r.status_code, code, message, tr_id)
            if attempt >= self.settings.max_retries:
                cls = KisRateLimitError if code == RATE_LIMIT_CODE else KisApiError
                raise cls(r.status_code, code or "http", message, tr_id)
            self._backoff(attempt, tr_id, code or f"http {r.status_code}")
            attempt += 1

    def _backoff(self, attempt: int, tr_id: str, reason: str) -> None:
        wait = min(self.settings.backoff_base_seconds * 2 ** attempt, self.settings.backoff_max_seconds)
        log.warning("KIS 재시도 %d/%d (tr_id=%s, %s), %.1f초 대기", attempt + 1, self.settings.max_retries,
                    tr_id, reason, wait)
        self._sleep(wait)
