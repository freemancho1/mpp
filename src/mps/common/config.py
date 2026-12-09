"""config/ 폴더의 YAML 설정과 저장소 루트 .env 를 읽는 공통 로더.

- 종목코드·임계값·경로는 코드에 상수로 두지 않고 모두 config/ 에서 읽는다
- 이 파일은 여러 모듈이 함께 쓰는 설정(경로, 실전/모의, 시장 운영)만 다룬다
  모듈 전용 설정(예: kis.yaml 의 minute)은 그 모듈이 read_config 로 읽어 자기 dataclass 로 바꾼다
- 실전/모의 모드는 YAML 이 아니라 .env 의 TRADING_MODE(PAPER|LIVE)로 받는다 (2026-11-27 결정)
  .env 는 Git 에 올리지 않으므로 저장소마다(mpp, mppx) 사람이 직접 정한다
- 시세 수집 서버는 주문 서버와 따로 .env 의 QUOTE_SERVER(PAPER|LIVE)로 받는다 (2026-12-08 결정)
"""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# 저장소 루트의 config/ 폴더 (src/mps/common/config.py 기준 상위 3단계)
DEFAULT_CONFIG_DIR: Path = Path(__file__).resolve().parents[3] / "config"

# 저장소 루트의 .env (Git 제외). KIS 키와 실전/모의 모드를 담는다
DEFAULT_ENV_FILE: Path = DEFAULT_CONFIG_DIR.parent / ".env"

# 실전/모의 모드를 담는 .env 키 (값: PAPER | LIVE, 대소문자 무시)
TRADING_MODE_ENV: str = "TRADING_MODE"

# 시세 수집 서버를 담는 .env 키 (값: PAPER | LIVE, 대소문자 무시). 주문 서버(TRADING_MODE)와 따로 정한다
QUOTE_SERVER_ENV: str = "QUOTE_SERVER"

# 데이터 루트를 바꿔 끼우는 환경변수 (테스트, mppx 처럼 다른 루트를 쓸 때)
DATA_ROOT_ENV: str = "MPP_DATA_ROOT"

PAPER: str = "paper"
LIVE: str = "live"
_TRADING_MODES: frozenset[str] = frozenset({PAPER, LIVE})


class ConfigError(ValueError):
    """설정 파일 내용이 규칙에 맞지 않을 때 발생한다."""


def read_config(name: str, config_dir: Path | None = None) -> dict[str, Any]:
    """config_dir/name YAML 을 dict 로 읽는다.

    입력: name (예: "kis.yaml"), config_dir (None 이면 저장소 config/)
    출력: dict (빈 파일이면 빈 dict)
    예외: 파일이 없거나 최상위가 매핑이 아니면 ConfigError
    """
    path = (config_dir or DEFAULT_CONFIG_DIR) / name
    if not path.is_file():
        raise ConfigError(f"설정 파일이 없습니다: {path}")
    with path.open(encoding="utf-8") as file:
        # safe_load: YAML 안의 임의 파이썬 객체 생성을 막는다
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"설정 파일 최상위는 매핑이어야 합니다: {path}")
    return data


def parse_hhmm(value: str, name: str = "time") -> dt.time:
    """'HH:MM' 문자열 → 벽시계 time. 형식이 틀리면 ConfigError."""
    hours, separator, minutes = str(value).partition(":")
    if not (separator and hours.isdigit() and minutes.isdigit()
            and 0 <= int(hours) < 24 and 0 <= int(minutes) < 60):
        raise ConfigError(f"{name} 은 'HH:MM' 형식이어야 합니다: {value}")
    return dt.time(int(hours), int(minutes))


# ----- 경로 -----

@dataclass(frozen=True)
class Paths:
    """데이터 루트 아래 경로 (모두 절대 경로). 폴더를 만들지는 않는다.

    data_root: 데이터 루트, db_file: 저장소 SQLite 파일, logs_dir: 실행 로그 폴더, train_dir: 학습 작업 폴더
    """

    data_root: Path
    db_file: Path
    logs_dir: Path
    train_dir: Path


def _relative_under_root(value: str, name: str) -> Path:
    """데이터 루트 기준 상대 경로만 받는다 (절대 경로·.. 로 루트 밖에 쓰는 것을 막는다)."""
    relative = Path(value)
    if not value or relative.is_absolute() or ".." in relative.parts:
        raise ConfigError(f"{name} 은 데이터 루트 아래 상대 경로여야 합니다: {value!r}")
    return relative


def load_paths(config_dir: Path | None = None) -> Paths:
    """데이터 루트와 DB·로그 경로를 읽는다.

    데이터 루트 결정 순서: 환경변수 MPP_DATA_ROOT → paths.yaml data_root
    출력: Paths (절대 경로)
    """
    data = read_config("paths.yaml", config_dir)
    # 환경변수가 있으면 먼저 쓴다 (테스트는 임시 폴더로 돌려 실제 데이터를 건드리지 않는다)
    root_value = os.environ.get(DATA_ROOT_ENV) or data.get("data_root")
    if not root_value:
        raise ConfigError(f"data_root 가 정해지지 않았습니다 ({DATA_ROOT_ENV} 또는 paths.yaml)")
    data_root = Path(str(root_value)).expanduser().resolve()
    db_file = data_root / _relative_under_root(str(data.get("db_file", "")), "db_file")
    logs_dir = data_root / _relative_under_root(str(data.get("logs_dir", "")), "logs_dir")
    train_dir = data_root / _relative_under_root(str(data.get("train_dir", "")), "train_dir")
    return Paths(data_root=data_root, db_file=db_file, logs_dir=logs_dir, train_dir=train_dir)


# ----- 실전/모의 -----

def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE 형식 파일을 읽는다. 주석·빈 줄은 건너뛰고, 값의 앞뒤 공백과 감싼 따옴표를 뗀다.

    입력: path (.env 경로)
    출력: dict (파일이 없으면 빈 dict). 값을 로그로 남기지 않는다
    """
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        # 빈 줄·주석·= 없는 줄은 건너뛴다
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        # KEY="값" 처럼 감싼 따옴표는 뗀다
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1].strip()
        values[key.strip()] = value
    return values


def load_trading_mode(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> str:
    """실전/모의 모드를 .env 의 TRADING_MODE 에서 읽는다.

    입력: env_file (None 이면 저장소 루트 .env),
          environ (None 이면 os.environ. 비어 있지 않은 TRADING_MODE 가 있으면 .env 보다 우선)
    출력: "paper" 또는 "live". 값이 없거나 비어 있으면 "paper"
    예외: PAPER/LIVE 가 아닌 값이면 실전으로 해석하지 않고 ConfigError
    """
    return _read_server_choice(TRADING_MODE_ENV, env_file, environ)


def load_quote_server(env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> str:
    """시세 수집(조회 전용)에 쓸 서버를 .env 의 QUOTE_SERVER 에서 읽는다.

    입력·출력·예외: load_trading_mode 와 같다 (키 이름만 QUOTE_SERVER)
    주문 서버(TRADING_MODE)와 관계없다. LIVE 여도 수집 모듈은 허용한 시세 TR 만 부른다 (2026-12-08 결정)
    """
    return _read_server_choice(QUOTE_SERVER_ENV, env_file, environ)


def _read_server_choice(key: str, env_file: Path | None, environ: Mapping[str, str] | None) -> str:
    """환경변수 → .env 순서로 key 를 읽어 "paper"/"live" 로 바꾼다. 없으면 "paper"."""
    environment = os.environ if environ is None else environ
    # 환경변수가 .env 보다 먼저다 (load_credentials 와 같은 순서. 테스트에서 바꿔 끼울 때)
    raw = environment.get(key, "").strip()
    if not raw:
        raw = read_env_file(env_file or DEFAULT_ENV_FILE).get(key, "").strip()
    # 값이 없으면 모의. 실전 서버는 사람이 .env 에 LIVE 라고 직접 써야만 쓴다 (CLAUDE.md 8절)
    if not raw:
        return PAPER
    mode = raw.lower()
    if mode not in _TRADING_MODES:
        raise ConfigError(f"{key} 는 PAPER 또는 LIVE 여야 합니다: {raw!r}")
    return mode


# ----- 시장 운영 정보 -----

@dataclass(frozen=True)
class Market:
    """market.yaml. 시각은 KST 벽시계 time (시간대는 calendar 에서 붙인다), 휴장일은 date 집합."""

    session_open: dt.time
    closing_auction_start: dt.time
    session_close: dt.time
    holidays: frozenset[dt.date]


def load_market(config_dir: Path | None = None) -> Market:
    """시장 운영 정보를 읽는다. 검증: 시작 < 동시호가 시작 ≤ 종료, 휴장일은 'YYYY-MM-DD'."""
    data = read_config("market.yaml", config_dir)
    try:
        session_open = parse_hhmm(data["session_open"], "session_open")
        auction_start = parse_hhmm(data["closing_auction_start"], "closing_auction_start")
        session_close = parse_hhmm(data["session_close"], "session_close")
    except KeyError as e:
        raise ConfigError(f"market.yaml 에 필수 항목이 없습니다: {e}") from e
    if not session_open < auction_start <= session_close:
        raise ConfigError("session_open < closing_auction_start <= session_close 이어야 합니다")
    holidays: set[dt.date] = set()
    for holiday in data.get("holidays") or []:
        try:
            # YAML 은 2026-01-01 을 date 로 바로 읽기도 하고 문자열로 두기도 해서 둘 다 받는다
            holidays.add(holiday if isinstance(holiday, dt.date) else dt.date.fromisoformat(str(holiday)))
        except ValueError as e:
            raise ConfigError(f"휴장일 형식이 잘못되었습니다: {holiday!r}") from e
    return Market(session_open, auction_start, session_close, frozenset(holidays))
