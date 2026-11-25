"""kis/master.py: 종목 마스터 해석. 2026-10-21 받은 실제 파일에서 몇 줄을 뽑은 fixture 를 쓴다."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest

from mps.common.config import ConfigError
from mps.kis.master import (
    LAYOUTS,
    MasterFormatError,
    MasterSource,
    fetch_master,
    load_master_sources,
    parse_master,
    read_master_lines,
)

FIXTURE = Path(__file__).parent / "fixtures" / "kis" / "kospi_code_sample.mst.txt"
KOSPI = LAYOUTS["kospi"]


def master_zip(text: str | None = None, name: str = KOSPI.member) -> bytes:
    """fixture 텍스트를 KIS 와 같은 형식(cp949, CRLF, zip)으로 싼다."""
    text = FIXTURE.read_text(encoding="utf-8") if text is None else text
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, text.replace("\n", "\r\n").encode("cp949"))
    return buffer.getvalue()


def test_parse_known_stocks() -> None:
    master = parse_master(read_master_lines(master_zip(), KOSPI), KOSPI).set_index("symbol")
    samsung = master.loc["005930"]
    assert samsung["name"] == "삼성전자" and samsung["group"] == "ST" and samsung["isin"] == "KR7005930003"
    assert samsung["base_price"] == 211500        # 2026-10-20 종가
    assert samsung["market_cap"] == 12364879      # 억원
    assert samsung["listed_date"] == "19750611" and not samsung["is_preferred"]
    assert master.loc["005935", "is_preferred"] and master.loc["00088K", "is_preferred"]
    assert master.loc["069500", "group"] == "EF"


def test_rejects_unexpected_zip_member_and_non_zip() -> None:
    with pytest.raises(MasterFormatError):
        read_master_lines(master_zip(name="../evil.mst"), KOSPI)
    with pytest.raises(MasterFormatError):
        read_master_lines(b"not a zip", KOSPI)


def test_rejects_short_line() -> None:
    with pytest.raises(MasterFormatError):
        parse_master(["005930   KR7005930003삼성전자"], KOSPI)


def test_fetch_master_adds_market() -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=master_zip())))
    master = fetch_master(MasterSource("KOSPI", "https://example.invalid/kospi.zip", "kospi"), http)
    assert len(master) == 7 and set(master["market"]) == {"KOSPI"}


def test_load_master_sources(config_dir: Path) -> None:
    assert load_master_sources()[0].layout == "kospi"
    (config_dir / "kis.yaml").write_text("masters:\n  - {market: KOSDAQ, url: 'https://x', layout: kosdaq}\n")
    with pytest.raises(ConfigError):
        load_master_sources(config_dir)
