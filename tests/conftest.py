"""공통 테스트 fixture."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mps.common import config as common_config
from mps.common.config import DATA_ROOT_ENV, DEFAULT_CONFIG_DIR, QUOTE_SERVER_ENV, TRADING_MODE_ENV

FIXTURES_DIR: Path = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolate_data_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """모든 테스트에서 데이터 루트를 임시 폴더로 돌려 실제 ~/projects/datas/mpp 를 건드리지 않게 한다."""
    root = tmp_path / "data_root"
    monkeypatch.setenv(DATA_ROOT_ENV, str(root))
    return root


@pytest.fixture(autouse=True)
def _isolate_trading_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """실제 .env 와 셸의 TRADING_MODE·QUOTE_SERVER 가 테스트 결과를 바꾸지 않게 비어 있는 임시 .env 를 기본값으로 둔다."""
    monkeypatch.delenv(TRADING_MODE_ENV, raising=False)
    # 시세 서버와 시세 전용 키도 셸 값이 끼어들지 않게 지운다 (키 이름은 mps.kis.rest 의 ENV_QUOTE_*)
    for name in (QUOTE_SERVER_ENV, "KIS_QUOTE_APP_KEY", "KIS_QUOTE_APP_SECRET"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "isolated.env"
    monkeypatch.setattr(common_config, "DEFAULT_ENV_FILE", env_file)
    return env_file


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """저장소 config/ 의 복사본. 테스트에서 고쳐도 원본은 그대로다."""
    destination = tmp_path / "config"
    shutil.copytree(DEFAULT_CONFIG_DIR, destination)
    return destination


@pytest.fixture
def store() -> Iterator[Any]:
    """마이그레이션을 적용한 메모리 DB 저장소 (mps.store.Store).

    import 를 fixture 안에 둔 이유: mppx 에서 common 만 친 단계에서도 이 conftest 로 test_common 이 돌게 하려는 것이다.
    """
    from mps.store import MEMORY, open_store

    with open_store(MEMORY) as opened:
        yield opened
