"""KIS 종목 마스터 해석 테스트. 2026-10-21 받은 실제 파일에서 몇 줄을 뽑은 fixture 를 쓴다."""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import httpx
import pytest

from mps.collect import kis_master

FIXTURE = Path(__file__).parent / "fixtures" / "kis" / "kospi_code_sample.mst.txt"
DAY = dt.date(2026, 10, 21)


def _zip(text: str | None = None, name: str = kis_master.KOSPI_MASTER_FILE) -> bytes:
    text = FIXTURE.read_text(encoding="utf-8") if text is None else text
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text.replace("\n", "\r\n").encode("cp949"))
    return buf.getvalue()


def test_parse_known_stocks() -> None:
    df = kis_master.parse_kospi_master(kis_master.read_master_text(_zip())).set_index("code")
    s = df.loc["005930"]
    assert s["name"] == "삼성전자" and s["group"] == "ST" and s["isin"] == "KR7005930003"
    assert s["base_price"] == 211500  # 2026-10-20 종가
    assert s["market_cap"] == 12364879  # 억원
    assert s["listed_date"] == "19750611" and not s["is_preferred"]
    assert df.loc["005935", "is_preferred"] and df.loc["00088K", "is_preferred"]
    assert df.loc["069500", "group"] == "EF"


def test_collect_symbols_stocks_only_by_market_cap() -> None:
    df = kis_master.parse_kospi_master(kis_master.read_master_text(_zip()))
    codes = kis_master.collect_symbols(df, ("ST",))
    assert codes[:3] == ["005930", "000660", "005935"]
    assert "069500" not in codes and "00088K" in codes and "0120G0" in codes
    assert all(df.set_index("code").loc[c, "group"] == "ST" for c in codes)


def test_rejects_unexpected_zip_member() -> None:
    with pytest.raises(kis_master.MasterFormatError):
        kis_master.read_master_text(_zip(name="../evil.mst"))
    with pytest.raises(kis_master.MasterFormatError):
        kis_master.read_master_text(b"not a zip")


def test_rejects_short_line() -> None:
    with pytest.raises(kis_master.MasterFormatError):
        kis_master.parse_kospi_master(["005930   KR7005930003삼성전자"])


def test_download_saves_once_and_never_overwrites(tmp_path: Path) -> None:
    hits = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url)
        return httpx.Response(200, content=_zip())

    http = httpx.Client(transport=httpx.MockTransport(handler))
    url = "https://example.invalid/kospi_code.mst.zip"
    p1 = kis_master.download_kospi_master(tmp_path, DAY, url, http)
    before = p1.read_bytes()
    p2 = kis_master.download_kospi_master(tmp_path, DAY, url, http)
    assert p1 == p2 == tmp_path / "2026-10-21" / kis_master.KOSPI_ZIP_NAME
    assert len(hits) == 1 and p1.read_bytes() == before
    assert [p.name for p in p1.parent.iterdir()] == [kis_master.KOSPI_ZIP_NAME]  # 임시 파일이 남지 않는다
    assert len(kis_master.load_kospi_master(p1)) == 7


def test_download_rejects_bad_content_without_saving(tmp_path: Path) -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>")))
    with pytest.raises(kis_master.MasterFormatError):
        kis_master.download_kospi_master(tmp_path, DAY, "https://example.invalid/x.zip", http)
    assert not kis_master.master_path(tmp_path, DAY).exists()


def test_master_settings() -> None:
    s = kis_master.load_master_settings()
    assert s.kospi_url.startswith("https://") and s.collect_groups == ("ST",)
