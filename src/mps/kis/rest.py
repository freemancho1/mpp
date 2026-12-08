"""KIS Open API REST 클라이언트 (동기). 수집 모듈과 거래 모듈이 함께 쓴다.

- 이 파일은 "어떻게 부르는가"만 다룬다 (인증·호출 한도·재시도). 무엇을 부르는지(경로·TR ID·응답 해석)는
  쓰는 쪽 모듈에 둔다. 예: 분봉 조회는 collect/minute.py
- 접근 토큰 발급과 파일 캐시, 호출 제한(APP KEY 하나당 하나), 재시도(지수 백오프)를 한곳에서 처리한다
- 동기 클라이언트다. 실시간 엔진에서는 이벤트 루프 밖(asyncio.to_thread)에서만 부른다
- 주문(POST)은 서버가 처리했을 수 있는 실패를 다시 보내지 않는다 (중복 주문 방지, KisOrderUnknownError)
- 접속 서버는 .env 의 TRADING_MODE 로 정한다 (없으면 PAPER = 모의투자 서버)
- 시세 수집용 조회 전용 클라이언트는 .env 의 QUOTE_SERVER 로 서버를 따로 정한다 (2026-12-08 결정)
  load_quote_settings + load_quote_credentials + allowed_get_tr_ids. 실전 서버는 조회 전용으로만 열린다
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

# read_env_file 은 common.config 로 옮겼다. 기존 import 경로(mps.kis.rest)도 그대로 쓰이게 다시 내보낸다
from mps.common.config import (
    DEFAULT_ENV_FILE,
    LIVE,
    PAPER,
    ConfigError,
    load_quote_server,
    load_trading_mode,
    read_config,
    read_env_file,
)

log = logging.getLogger(__name__)

ENV_APP_KEY: str = "KIS_APP_KEY"
ENV_APP_SECRET: str = "KIS_APP_SECRET"
ENV_ACCOUNT_NO: str = "KIS_ACCOUNT_NO"
ENV_ACCOUNT_PRODUCT_CODE: str = "KIS_ACCOUNT_PRODUCT_CODE"
# 시세 수집 전용 키 (실전 계좌의 APP KEY). QUOTE_SERVER=LIVE 일 때만 읽는다. 계좌번호는 두지 않는다
ENV_QUOTE_APP_KEY: str = "KIS_QUOTE_APP_KEY"
ENV_QUOTE_APP_SECRET: str = "KIS_QUOTE_APP_SECRET"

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


class KisReadOnlyError(RuntimeError):
    """조회 전용 클라이언트로 주문·접속키 발급·허용 목록 밖 조회를 하려 할 때, 또는 실전 서버 클라이언트를
    허용 목록 없이 만들려 할 때 발생한다. 요청은 서버로 나가지 않는다.

    KisApiError 를 상속하지 않는다: 수집 단계가 종목 오류로 삼키고 계속 돌지 않고 바로 멈추게 하려는 것이다.
    """


class KisCallsDisabledError(ConfigError):
    """kis.yaml calls_enabled 가 true 가 아닌 저장소에서 KIS 클라이언트를 만들려 할 때 발생한다."""


@dataclass(frozen=True)
class KisCredentials:
    """KIS 접속 정보. 계좌 항목은 시세 조회만 할 때 비어 있어도 된다."""

    app_key: str = field(repr=False)
    app_secret: str = field(repr=False)
    account_no: str = field(default="", repr=False)
    account_product_code: str = ""


@dataclass(frozen=True)
class KisSettings:
    """config/kis.yaml + .env 의 TRADING_MODE. 시간 단위는 초."""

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
    # 이 저장소에서 KIS 를 불러도 되는지 (kis.yaml calls_enabled). APP KEY 하나를 한 저장소만 쓰게 한다
    calls_enabled: bool = False


@dataclass(frozen=True)
class KisResponse:
    """성공 응답. body: JSON 본문, tr_cont: 연속 조회 헤더 ("M"/"F" 이면 다음 페이지 있음)."""

    body: dict[str, Any]
    tr_cont: str = ""


def load_credentials(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> KisCredentials:
    """KIS 키·계좌를 읽는다.

    입력: env_file (None 이면 저장소 루트 .env), environ (None 이면 os.environ. 비어 있지 않은 값이 .env 보다 우선)
    출력: KisCredentials
    검증: APP KEY·SECRET 필수, 계좌번호는 비었거나 8자리 숫자, 상품코드는 비었거나 2자리 숫자
    """
    values = _env_values((ENV_APP_KEY, ENV_APP_SECRET, ENV_ACCOUNT_NO, ENV_ACCOUNT_PRODUCT_CODE), env_file, environ)
    credentials = KisCredentials(
        app_key=values.get(ENV_APP_KEY, ""),
        app_secret=values.get(ENV_APP_SECRET, ""),
        account_no=values.get(ENV_ACCOUNT_NO, ""),
        account_product_code=values.get(ENV_ACCOUNT_PRODUCT_CODE, ""),
    )
    # 값이 잘못돼도 오류 메시지에 값 자체는 넣지 않는다 (키·계좌번호가 로그에 남지 않게)
    if not credentials.app_key or not credentials.app_secret:
        raise ConfigError(f"{ENV_APP_KEY}, {ENV_APP_SECRET} 가 비어 있습니다 (.env 확인)")
    if credentials.account_no and not (len(credentials.account_no) == 8 and credentials.account_no.isdigit()):
        raise ConfigError(f"{ENV_ACCOUNT_NO} 는 계좌번호 앞 8자리 숫자여야 합니다")
    if credentials.account_product_code and not (
        len(credentials.account_product_code) == 2 and credentials.account_product_code.isdigit()
    ):
        raise ConfigError(f"{ENV_ACCOUNT_PRODUCT_CODE} 는 2자리 숫자여야 합니다")
    return credentials


def load_quote_credentials(mode: str, env_file: Path | None = None,
                           environ: Mapping[str, str] | None = None) -> KisCredentials:
    """시세 수집(조회 전용)용 키를 읽는다. 계좌 칸은 늘 비운다 (조회에 계좌가 필요 없고, 실전 계좌번호를 들고 다니지 않게).

    입력: mode (load_quote_settings 결과의 mode: "paper" | "live"), env_file·environ (load_credentials 와 같은 순서)
    출력: KisCredentials (account_no·account_product_code 는 빈 값)
          paper → KIS_APP_KEY/SECRET (모의 키, 지금까지와 같다), live → KIS_QUOTE_APP_KEY/SECRET (실전 키)
    예외: 해당 키가 비어 있으면 ConfigError (값은 메시지에 넣지 않는다)
    """
    if mode == PAPER:
        paper = load_credentials(env_file, environ)
        return KisCredentials(app_key=paper.app_key, app_secret=paper.app_secret)
    if mode != LIVE:
        raise ConfigError(f"알 수 없는 시세 서버: {mode!r}")
    values = _env_values((ENV_QUOTE_APP_KEY, ENV_QUOTE_APP_SECRET), env_file, environ)
    credentials = KisCredentials(app_key=values.get(ENV_QUOTE_APP_KEY, ""),
                                 app_secret=values.get(ENV_QUOTE_APP_SECRET, ""))
    if not credentials.app_key or not credentials.app_secret:
        raise ConfigError(f"QUOTE_SERVER=LIVE 인데 {ENV_QUOTE_APP_KEY}, {ENV_QUOTE_APP_SECRET} 가 비어 있습니다 (.env 확인)")
    return credentials


def _env_values(keys: tuple[str, ...], env_file: Path | None, environ: Mapping[str, str] | None) -> dict[str, str]:
    """.env 값에 비어 있지 않은 환경변수를 덮어쓴 dict (keys 에 든 것만 덮어쓴다)."""
    values = read_env_file(env_file or DEFAULT_ENV_FILE)
    environment = os.environ if environ is None else environ
    # 환경변수에 값이 있으면 .env 보다 먼저 쓴다 (테스트·다른 계좌로 바꿔 끼울 때)
    for key in keys:
        if environment.get(key, "").strip():
            values[key] = environment[key].strip()
    return values


def load_kis_settings(
    config_dir: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> KisSettings:
    """config/kis.yaml 을 읽고 .env 의 TRADING_MODE 에 맞는 서버를 고른다.

    입력: config_dir (None 이면 저장소 config/), env_file·environ (load_trading_mode 로 넘긴다)
    출력: KisSettings. mode 는 load_trading_mode 결과 (없으면 paper)
    검증: 해당 mode 의 서버 주소 존재, 호출 한도·재시도 값은 양수
    """
    return _build_settings(read_config("kis.yaml", config_dir), load_trading_mode(env_file, environ))


def load_quote_settings(
    config_dir: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> KisSettings:
    """시세 수집용 설정. 서버만 .env 의 QUOTE_SERVER 로 고르고 나머지는 load_kis_settings 와 같다.

    입력·검증: load_kis_settings 와 같다
    출력: KisSettings. mode 는 시세 서버 ("paper" | "live"), requests_per_second 는 그 서버 값
    이 설정으로 만든 클라이언트는 allowed_get_tr_ids 를 줘야 한다 (live 는 없으면 생성 거부)
    """
    return _build_settings(read_config("kis.yaml", config_dir), load_quote_server(env_file, environ))


def _build_settings(data: Mapping[str, Any], mode: str) -> KisSettings:
    """kis.yaml 내용과 서버(mode)로 KisSettings 를 만든다. 호출 한도는 서버별 값이 있으면 그것을 쓴다."""
    try:
        # 모드(paper/live)에 맞는 서버 주소를 고른다. 이 파일에서 모드를 바꾸지 않는다
        server = data["servers"][mode]
        rest, token = data["rest"], data["token"]
        # 호출 한도는 서버마다 다르다 (모의 실측 초당 약 1회, 실전은 KIS 안내 약 20회). 없으면 rest 의 기본값
        rate = server.get("requests_per_second", rest["requests_per_second"])
        settings = KisSettings(
            mode=mode,
            rest_url=str(server["rest"]),
            ws_url=str(server["ws"]),
            requests_per_second=float(rate),
            timeout_seconds=float(rest["timeout_seconds"]),
            max_retries=int(rest["max_retries"]),
            backoff_base_seconds=float(rest["backoff_base_seconds"]),
            backoff_max_seconds=float(rest["backoff_max_seconds"]),
            token_cache_dir=Path(str(token["cache_dir"])).expanduser(),
            refresh_margin_seconds=float(token["refresh_margin_seconds"]),
            issue_retry_wait_seconds=float(token["issue_retry_wait_seconds"]),
            # YAML 에 true 라고 정확히 써야만 켜진다 (문자열 "false" 같은 값을 참으로 읽지 않게)
            calls_enabled=data.get("calls_enabled") is True,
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
        # 호출 사이 최소 간격 (초)
        self._interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        # 다음 호출이 허용되는 시각 (처음에는 바로 허용)
        self._next_allowed_at: float | None = None

    def acquire(self) -> float:
        """다음 호출 차례까지 기다린다. 출력: 기다린 시간(초)."""
        now = self._clock()
        wait_seconds = 0.0 if self._next_allowed_at is None else max(0.0, self._next_allowed_at - now)
        if wait_seconds > 0:
            self._sleep(wait_seconds)
        # 오래 쉬었다가 와도 "밀린 몫"을 몰아 쓰지 않게, 지금 시각과 예정 시각 중 늦은 쪽에서 간격을 더한다
        self._next_allowed_at = max(now, self._next_allowed_at or now) + self._interval
        return wait_seconds


class TokenStore:
    """접근 토큰 파일 캐시. 파일 이름에 mode 와 APP KEY 해시를 넣어 키가 바뀌면 캐시를 쓰지 않는다.

    파일 권한은 600, 폴더는 700 으로 만든다. expires_at 은 UNIX epoch 초.
    """

    def __init__(self, cache_dir: Path, mode: str, app_key: str) -> None:
        # 키 자체가 아니라 해시 앞 12자리만 파일 이름에 넣는다 (키가 파일 목록에 드러나지 않게)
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
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        # 처음 만들 때부터 600 권한 (만든 뒤 chmod 하면 그 사이 다른 사용자가 읽을 틈이 생긴다)
        file_descriptor = os.open(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as file:
            json.dump({"access_token": token, "expires_at": expires_at}, file)
        # 다 쓴 뒤 한 번에 교체 → 읽는 쪽이 반쯤 쓴 파일을 보지 않는다
        os.replace(tmp_path, self.path)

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
          clock (epoch 초, 토큰 만료 판단), sleep, monotonic (호출 간격),
          allowed_get_tr_ids (주어지면 조회 전용: 이 TR ID 의 GET 과 토큰 발급만 보낸다. 나머지는 KisReadOnlyError)
    calls: 실제로 보낸 HTTP 요청 수 (토큰 발급 포함)
    예외: 실전 서버(mode=live) 설정인데 allowed_get_tr_ids 가 없으면 KisReadOnlyError
          (2026-12-08 결정: 실전 서버는 수집 모듈의 시세 조회에만 쓴다. CLAUDE.md 8절)
    """

    def __init__(self, settings: KisSettings, credentials: KisCredentials, http: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 monotonic: Callable[[], float] = time.monotonic,
                 allowed_get_tr_ids: frozenset[str] | None = None) -> None:
        # 같은 APP KEY 로 두 저장소(mpp, mppx)가 동시에 부르면 호출 한도를 넘는다. 꺼진 저장소는 시작부터 막는다
        if not settings.calls_enabled:
            raise KisCallsDisabledError(
                "이 저장소는 KIS 호출이 꺼져 있습니다 (config/kis.yaml calls_enabled: false). "
                "APP KEY 는 지금 다른 저장소(mppx)가 쓴다")
        # 실전 서버는 조회 전용으로만 연다. 주문이 실전 계좌로 나가는 길을 코드에서 막는다
        if settings.mode == LIVE and not allowed_get_tr_ids:
            raise KisReadOnlyError("실전 서버 클라이언트는 조회 전용(allowed_get_tr_ids)으로만 만든다")
        self.settings = settings
        self._credentials = credentials
        self._allowed_get_tr_ids = None if allowed_get_tr_ids is None else frozenset(allowed_get_tr_ids)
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
        return self._credentials

    @property
    def read_only(self) -> bool:
        """조회 전용 클라이언트인지 (allowed_get_tr_ids 가 주어졌는지)."""
        return self._allowed_get_tr_ids is not None

    def _check_allowed(self, method: str, tr_id: str) -> None:
        """조회 전용이면 허용 목록 밖 요청을 보내기 전에 막는다."""
        if self._allowed_get_tr_ids is None:
            return
        if method != "GET" or tr_id not in self._allowed_get_tr_ids:
            raise KisReadOnlyError(f"조회 전용 클라이언트({self.settings.mode})에서 허용하지 않는 요청: {method} {tr_id}")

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
        payload = {"grant_type": "client_credentials", "appkey": self._credentials.app_key,
                   "appsecret": self._credentials.app_secret}
        for attempt in range(2):
            response = self._post_auth("/oauth2/tokenP", payload, "tokenP")
            body = _json(response)
            if response.status_code == 200 and body.get("access_token"):
                self._token = str(body["access_token"])
                self._expires_at = self._clock() + float(body.get("expires_in", 86400))
                self._store.save(self._token, self._expires_at)
                log.info("KIS 접근 토큰 발급 (mode=%s, 만료 %s)", self.settings.mode,
                         body.get("access_token_token_expired", "?"))
                return self._token
            code = str(body.get("error_code") or body.get("msg_cd") or "")
            message = str(body.get("error_description") or body.get("msg1") or "")
            # 토큰 발급은 1분에 한 번만 된다. 처음 걸렸을 때만 기다렸다 한 번 더 시도한다
            if code == TOKEN_ISSUE_LIMIT_CODE and attempt == 0:
                log.warning("토큰 발급 제한, %.0f초 후 재시도", self.settings.issue_retry_wait_seconds)
                self._sleep(self.settings.issue_retry_wait_seconds)
                continue
            raise KisApiError(response.status_code, code, message, "tokenP")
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
        """WebSocket 접속키를 발급한다 (캐시하지 않는다). 조회 전용 클라이언트에서는 KisReadOnlyError."""
        # 실시간 시세·체결 통보는 거래 모듈 몫이다. 조회 전용(시세 수집)에는 필요 없다
        self._check_allowed("WS", "Approval")
        response = self._post_auth("/oauth2/Approval", {"grant_type": "client_credentials",
                                                        "appkey": self._credentials.app_key,
                                                        "secretkey": self._credentials.app_secret}, "Approval")
        body = _json(response)
        if response.status_code != 200 or not body.get("approval_key"):
            raise KisApiError(response.status_code, str(body.get("error_code") or body.get("msg_cd") or ""),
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
        """GET·POST 공통 호출. 재시도 규칙은 get·post docstring 참조."""
        # 토큰 발급보다 먼저 검사한다: 허용하지 않는 요청은 어떤 HTTP 도 보내지 않는다
        self._check_allowed(method, tr_id)
        is_post = method == "POST"
        token_retried = False
        attempt = 0
        while True:
            # KIS 공통 헤더: 접근 토큰 + 앱 키 + 거래 ID. custtype P = 개인
            headers = {
                "content-type": "application/json; charset=utf-8",
                "authorization": f"Bearer {self.access_token()}",
                "appkey": self._credentials.app_key,
                "appsecret": self._credentials.app_secret,
                "tr_id": tr_id,
                "custtype": "P",
            }
            # 연속 조회(다음 페이지)일 때만 tr_cont 를 붙인다
            if tr_cont:
                headers["tr_cont"] = tr_cont
            # 모든 호출은 같은 호출 한도(초당 약 1회)를 지나간다
            self._limiter.acquire()
            try:
                if is_post:
                    response = self._http.post(path, json=dict(body or {}), headers=headers)
                else:
                    response = self._http.get(path, params=dict(params or {}), headers=headers)
            except httpx.TransportError as e:
                self.calls += 1
                # 연결 자체가 안 됐으면 요청이 서버에 가지 않았다 → 주문이어도 다시 보내도 안전하다
                request_not_sent = isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout))
                # 보낸 뒤 응답을 못 받은 주문은 처리됐을 수 있다 → 다시 보내면 중복 주문 위험
                if is_post and not request_not_sent:
                    raise KisOrderUnknownError(None, "unknown", type(e).__name__, tr_id) from e
                if attempt >= self.settings.max_retries:
                    raise KisApiError(None, "network", type(e).__name__, tr_id) from e
                self._backoff(attempt, tr_id, type(e).__name__)
                attempt += 1
                continue
            self.calls += 1
            response_body = _json(response)
            code = str(response_body.get("msg_cd") or "")
            # 성공: HTTP 200 이고 rt_cd 가 "0"
            if response.status_code == 200 and response_body.get("rt_cd") == "0":
                return KisResponse(body=response_body, tr_cont=response.headers.get("tr_cont", ""))
            message = str(response_body.get("msg1") or "").strip()
            # 토큰이 무효·만료로 거부되면 처리되지 않은 것이므로 새로 발급해 한 번만 다시 보낸다
            if code in TOKEN_INVALID_CODES and not token_retried:
                log.warning("접근 토큰 거부 (%s), 새로 발급", code)
                self._invalidate_token()
                token_retried = True
                continue
            # 게이트웨이 코드 없는 5xx: 서버 쪽 일시 오류. 주문이면 처리 여부를 알 수 없다
            server_error = response.status_code >= 500 and not code
            if is_post and server_error:
                raise KisOrderUnknownError(response.status_code, "unknown", message, tr_id)
            # 다시 보낼 수 있는 경우: 호출 한도 초과(서버가 처리하지 않음), 조회의 5xx
            retryable = code == RATE_LIMIT_CODE or server_error
            if not retryable:
                # 업무 오류(주문 거부, 잘못된 키 등)는 다시 보내도 같으니 바로 올린다
                raise KisApiError(response.status_code, code, message, tr_id)
            if attempt >= self.settings.max_retries:
                error_class = KisRateLimitError if code == RATE_LIMIT_CODE else KisApiError
                raise error_class(response.status_code, code or "http", message, tr_id)
            self._backoff(attempt, tr_id, code or f"http {response.status_code}")
            attempt += 1

    def _backoff(self, attempt: int, tr_id: str, reason: str) -> None:
        """지수 백오프 대기: 1, 2, 4, 8 … 초, 최대 backoff_max_seconds."""
        wait_seconds = min(self.settings.backoff_base_seconds * 2 ** attempt, self.settings.backoff_max_seconds)
        log.warning("KIS 재시도 %d/%d (tr_id=%s, %s), %.1f초 대기", attempt + 1, self.settings.max_retries,
                    tr_id, reason, wait_seconds)
        self._sleep(wait_seconds)
