"""KIS 종목 마스터 파일 다운로드·해석.

- KIS 는 매일 아침 시장별 종목 마스터(zip 안의 .mst 고정폭 텍스트)를 공개 주소에 올린다
- 이 파일은 받아서 DataFrame 으로 바꾸는 데까지만 한다. DB 저장은 collect/master.py 가 한다
- zip 은 디스크에 풀지 않고 메모리에서 읽는다 (외부 파일이므로 압축 해제 경로를 쓰지 않는다)
- 한 줄 = 앞부분(단축코드 9, 표준코드 12, 한글명 가변) + 뒷부분 고정폭 (KIS 공개 샘플 코드의 필드 배치)
- 시장별 배치는 LAYOUTS 에 둔다. 지금은 KOSPI 만 있다. KOSDAQ 은 배치를 확인한 뒤 더한다
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from mps.common.config import ConfigError, read_config

# 받은 zip·압축 해제 크기 상한 (정상 파일은 약 120KB). 엉뚱한 파일·압축 폭탄을 막는다
_MAX_ZIP_BYTES: int = 20 * 1024 * 1024
_MAX_MEMBER_BYTES: int = 50 * 1024 * 1024
# 앞부분 고정 길이: 단축코드 9 + 표준코드(ISIN) 12
_HEAD_FIXED: int = 21

# KOSPI 뒷부분 고정폭 필드 (이름, 폭). 폭 합계 227
_KOSPI_FIELDS: tuple[tuple[str, int], ...] = (
    ("group", 2), ("cap_size", 1), ("sector_l", 4), ("sector_m", 4), ("sector_s", 4),
    ("manufacturing", 1), ("low_liquidity", 1), ("governance", 1), ("kospi200_sector", 1), ("kospi100", 1),
    ("kospi50", 1), ("krx", 1), ("etp", 1), ("elw", 1), ("krx100", 1),
    ("krx_auto", 1), ("krx_semi", 1), ("krx_bio", 1), ("krx_bank", 1), ("spac", 1),
    ("krx_energy", 1), ("krx_steel", 1), ("short_overheat", 1), ("krx_media", 1), ("krx_construction", 1),
    ("non1", 1), ("krx_securities", 1), ("krx_ship", 1), ("krx_insurance", 1), ("krx_transport", 1),
    ("sri", 1), ("base_price", 9), ("trade_unit", 5), ("after_hours_unit", 5), ("halted", 1),
    ("liquidation", 1), ("managed", 1), ("market_warning", 2), ("warning_notice", 1), ("unfaithful", 1),
    ("backdoor", 1), ("lock", 2), ("par_change", 2), ("capital_increase", 2), ("margin_rate", 3),
    ("credit_able", 1), ("credit_period", 3), ("prev_volume", 12), ("par_value", 12), ("listed_date", 8),
    ("listed_shares", 15), ("capital", 21), ("fiscal_month", 2), ("ipo_price", 7), ("preferred", 1),
    ("short_overheat2", 1), ("abnormal_surge", 1), ("krx300", 1), ("kospi", 1), ("sales", 9),
    ("operating_income", 9), ("ordinary_income", 9), ("net_income", 5), ("roe", 9), ("base_ym", 8),
    ("market_cap", 9), ("group_company", 3), ("credit_limit_over", 1), ("collateral_loan", 1), ("lendable", 1),
)

# 정수로 바꿀 필드: base_price 원, prev_volume 주, listed_shares 주, market_cap 억원
_INT_FIELDS: tuple[str, ...] = ("base_price", "prev_volume", "listed_shares", "market_cap")


class MasterFormatError(ValueError):
    """마스터 파일 형식이 예상과 다를 때 발생한다."""


@dataclass(frozen=True)
class MasterLayout:
    """시장별 마스터 파일 배치. member: zip 안 파일 이름, fields: 뒷부분 고정폭 필드."""

    member: str
    fields: tuple[tuple[str, int], ...]

    @property
    def tail_width(self) -> int:
        return sum(width for _, width in self.fields)


LAYOUTS: dict[str, MasterLayout] = {
    "kospi": MasterLayout(member="kospi_code.mst", fields=_KOSPI_FIELDS),
}
assert LAYOUTS["kospi"].tail_width == 227


@dataclass(frozen=True)
class MasterSource:
    """config/kis.yaml masters 의 한 항목. market: 저장할 시장 이름, url: zip 주소, layout: LAYOUTS 키."""

    market: str
    url: str
    layout: str


def load_master_sources(config_dir: Path | None = None) -> list[MasterSource]:
    """kis.yaml masters 를 읽는다. 검증: https 주소, 아는 layout."""
    data = read_config("kis.yaml", config_dir)
    sources: list[MasterSource] = []
    for item in data.get("masters") or []:
        try:
            source = MasterSource(market=str(item["market"]), url=str(item["url"]), layout=str(item["layout"]))
        except (KeyError, TypeError) as e:
            raise ConfigError(f"kis.yaml masters 항목이 잘못되었습니다: {item!r}") from e
        if not source.url.startswith("https://"):
            raise ConfigError(f"마스터 주소는 https 여야 합니다: {source.url}")
        if source.layout not in LAYOUTS:
            raise ConfigError(f"모르는 마스터 layout 입니다: {source.layout} (가능: {sorted(LAYOUTS)})")
        sources.append(source)
    if not sources:
        raise ConfigError("kis.yaml masters 가 비어 있습니다")
    return sources


def download_master(url: str, http: httpx.Client | None = None) -> bytes:
    """마스터 zip 을 받아 바이트로 돌려준다.

    입력: url, http (테스트용 주입. None 이면 새 클라이언트)
    출력: zip 바이트 (크기만 확인. 내용 확인은 read_master_lines)
    예외: HTTP 오류는 httpx.HTTPStatusError, 너무 크면 MasterFormatError
    """
    # 리다이렉트를 따라가지 않는다 (설정한 주소가 아닌 곳에서 받지 않게)
    client = http or httpx.Client(timeout=30, follow_redirects=False)
    try:
        response = client.get(url)
        response.raise_for_status()
        content = response.content
    finally:
        if http is None:
            client.close()
    if len(content) > _MAX_ZIP_BYTES:
        raise MasterFormatError(f"마스터 파일이 너무 큽니다: {len(content)} bytes")
    return content


def read_master_lines(zip_bytes: bytes, layout: MasterLayout) -> list[str]:
    """zip 바이트 → 마스터 줄 목록 (cp949 해석, 줄바꿈 제거, 빈 줄 제외)."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as e:
        raise MasterFormatError("zip 파일이 아닙니다") from e
    with archive:
        # 안에 정해진 파일 하나만 있어야 한다 (다른 파일이 섞였으면 받은 것이 이상한 것)
        names = archive.namelist()
        if names != [layout.member]:
            raise MasterFormatError(f"zip 안 파일이 예상과 다릅니다: {names}")
        # 압축을 풀기 전에 풀린 크기부터 확인한다 (압축 폭탄 방지)
        if archive.getinfo(layout.member).file_size > _MAX_MEMBER_BYTES:
            raise MasterFormatError("마스터 파일이 너무 큽니다")
        raw_bytes = archive.read(layout.member)
    raw_lines = [raw_line.rstrip(b"\r") for raw_line in raw_bytes.split(b"\n") if raw_line.strip()]
    if not raw_lines:
        raise MasterFormatError("마스터 파일이 비어 있습니다")
    # 한글 종목명은 cp949 로 인코딩되어 있다
    return [raw_line.decode("cp949") for raw_line in raw_lines]


def parse_master(lines: list[str], layout: MasterLayout) -> pd.DataFrame:
    """마스터 줄 목록 → DataFrame.

    출력 컬럼: symbol(단축코드), isin, name, layout.fields 의 이름들, is_preferred(bool)
    - _INT_FIELDS 는 정수 (빈칸은 0), 나머지는 앞뒤 공백을 뗀 문자열
    예외: 줄이 짧거나 고정폭 부분에 한글이 섞였거나 단축코드가 중복되면 MasterFormatError
    """
    width = layout.tail_width
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if len(line) <= width + _HEAD_FIXED:
            raise MasterFormatError(f"{line_number}번째 줄이 너무 짧습니다")
        # 한글 이름 길이가 줄마다 달라서 뒷부분은 끝에서부터 잘라야 정확하다
        head, tail = line[:-width], line[-width:]
        if not tail.isascii():
            raise MasterFormatError(f"{line_number}번째 줄 고정폭 부분에 ASCII 가 아닌 글자가 있습니다")
        # 앞부분: 0~8 단축코드(9칸 중 앞 6자리 + 공백), 9~20 ISIN, 21~ 종목명
        record: dict[str, Any] = {"symbol": head[0:9].strip(), "isin": head[9:_HEAD_FIXED].strip(),
                                  "name": head[_HEAD_FIXED:].strip()}
        position = 0
        for name, field_width in layout.fields:
            record[name] = tail[position:position + field_width].strip()
            position += field_width
        records.append(record)
    master = pd.DataFrame(records)
    for column in _INT_FIELDS:
        if column in master:
            master[column] = pd.to_numeric(master[column], errors="coerce").fillna(0).astype("int64")
    # preferred 필드: "0" 이면 보통주, 그 밖의 값이면 우선주 종류 코드
    master["is_preferred"] = master["preferred"].ne("0") & master["preferred"].ne("")
    if master["symbol"].duplicated().any():
        raise MasterFormatError("단축코드가 중복되었습니다")
    return master


def fetch_master(source: MasterSource, http: httpx.Client | None = None) -> pd.DataFrame:
    """source 의 마스터를 받아 해석한다. 출력: parse_master 결과에 market 컬럼을 더한 DataFrame."""
    layout = LAYOUTS[source.layout]
    master = parse_master(read_master_lines(download_master(source.url, http), layout), layout)
    master["market"] = source.market
    return master
