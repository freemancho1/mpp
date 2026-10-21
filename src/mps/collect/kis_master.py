"""KIS 종목 마스터 파일 (kospi_code.mst) 다운로드·해석.

- 원본 zip 을 raw/listing/<받은 날짜 KST>/kospi_code.mst.zip 으로 그대로 저장한다 (추가 전용, 덮어쓰지 않음)
- 해석은 zip 을 디스크에 풀지 않고 메모리에서 읽는다 (외부 파일이므로 압축 해제 경로를 쓰지 않는다)
- 한 줄 = 앞부분(단축코드 9, 표준코드 12, 한글명) + 뒷부분 227자 고정폭 (KIS 공개 샘플 코드의 필드 배치)
"""

from __future__ import annotations

import datetime as dt
import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
import pandas as pd

from mps.common.config import ConfigError, read_config

KOSPI_MASTER_FILE: str = "kospi_code.mst"
KOSPI_ZIP_NAME: str = "kospi_code.mst.zip"
_MAX_ZIP_BYTES: int = 20 * 1024 * 1024  # 정상 파일은 약 120KB
_MAX_MEMBER_BYTES: int = 50 * 1024 * 1024

# 뒷부분 고정폭 필드 (이름, 폭). 폭 합계 227
_PART2_FIELDS: tuple[tuple[str, int], ...] = (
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
PART2_WIDTH: int = sum(w for _, w in _PART2_FIELDS)
assert PART2_WIDTH == 227

_INT_FIELDS: tuple[str, ...] = ("base_price", "prev_volume", "listed_shares", "market_cap")


class MasterFormatError(ValueError):
    """마스터 파일 형식이 예상과 다를 때 발생한다."""


@dataclass(frozen=True)
class MasterSettings:
    """config/kis.yaml master."""

    kospi_url: str
    collect_groups: tuple[str, ...]


def load_master_settings(config_dir: Path | None = None) -> MasterSettings:
    """kis.yaml 의 master 를 읽는다. 검증: https 주소, 그룹코드 2글자."""
    data = read_config("kis.yaml", config_dir)
    try:
        m = data["master"]
        s = MasterSettings(kospi_url=str(m["kospi_url"]), collect_groups=tuple(str(g) for g in m["collect_groups"]))
    except KeyError as e:
        raise ConfigError(f"kis.yaml master 에 필수 항목이 없습니다: {e}") from e
    if not s.kospi_url.startswith("https://"):
        raise ConfigError(f"마스터 주소는 https 여야 합니다: {s.kospi_url}")
    if not s.collect_groups or any(len(g) != 2 for g in s.collect_groups):
        raise ConfigError(f"collect_groups 는 2글자 그룹코드 목록이어야 합니다: {s.collect_groups}")
    return s


def master_path(listing_dir: Path, day: dt.date) -> Path:
    """받은 날짜(KST)별 원본 zip 경로."""
    return listing_dir / day.isoformat() / KOSPI_ZIP_NAME


def download_kospi_master(listing_dir: Path, day: dt.date, url: str, http: httpx.Client | None = None) -> Path:
    """마스터 zip 을 받아 저장한다. 그날 파일이 이미 있으면 받지 않고 그 경로를 돌려준다.

    입력: listing_dir (raw/listing), day (받은 날짜 KST), url, http (테스트용 주입)
    출력: 저장된 zip 경로. 받은 내용이 zip 이 아니거나 너무 크면 MasterFormatError (저장하지 않는다)
    """
    path = master_path(listing_dir, day)
    if path.is_file():
        return path
    client = http or httpx.Client(timeout=30, follow_redirects=False)
    try:
        r = client.get(url)
        r.raise_for_status()
        content = r.content
    finally:
        if http is None:
            client.close()
    if len(content) > _MAX_ZIP_BYTES:
        raise MasterFormatError(f"마스터 파일이 너무 큽니다: {len(content)} bytes")
    read_master_text(content)  # 형식 확인 후에만 저장한다
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}.{os.getpid()}")
    tmp.write_bytes(content)
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass  # 같은 날 다른 실행이 먼저 저장했다. 기존 파일을 그대로 쓴다
    finally:
        tmp.unlink()
    return path


def read_master_text(zip_bytes: bytes) -> list[str]:
    """zip 바이트에서 kospi_code.mst 를 읽어 줄 목록(cp949 해석, 줄바꿈 제거)으로 돌려준다."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as e:
        raise MasterFormatError("zip 파일이 아닙니다") from e
    with zf:
        names = zf.namelist()
        if names != [KOSPI_MASTER_FILE]:
            raise MasterFormatError(f"zip 안 파일이 예상과 다릅니다: {names}")
        info = zf.getinfo(KOSPI_MASTER_FILE)
        if info.file_size > _MAX_MEMBER_BYTES:
            raise MasterFormatError(f"마스터 파일이 너무 큽니다: {info.file_size} bytes")
        raw = zf.read(KOSPI_MASTER_FILE)
    lines = [ln.rstrip(b"\r") for ln in raw.split(b"\n") if ln.strip()]
    if not lines:
        raise MasterFormatError("마스터 파일이 비어 있습니다")
    return [ln.decode("cp949") for ln in lines]


def parse_kospi_master(lines: list[str]) -> pd.DataFrame:
    """마스터 줄 목록 → DataFrame.

    출력 컬럼: code(단축코드), isin, name, _PART2_FIELDS 이름들. base_price(원), prev_volume(주),
    listed_shares(주), market_cap(억원) 은 정수, 나머지는 문자열. is_preferred = preferred 가 "0" 이 아님
    """
    records = []
    for i, line in enumerate(lines):
        if len(line) <= PART2_WIDTH + 21:
            raise MasterFormatError(f"{i + 1}번째 줄이 너무 짧습니다")
        head, tail = line[:-PART2_WIDTH], line[-PART2_WIDTH:]
        if not tail.isascii():
            raise MasterFormatError(f"{i + 1}번째 줄 고정폭 부분에 ASCII 가 아닌 글자가 있습니다")
        rec: dict[str, object] = {"code": head[0:9].strip(), "isin": head[9:21].strip(), "name": head[21:].strip()}
        pos = 0
        for name, width in _PART2_FIELDS:
            rec[name] = tail[pos:pos + width].strip()
            pos += width
        records.append(rec)
    df = pd.DataFrame(records)
    for col in _INT_FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
    df["is_preferred"] = df["preferred"].ne("0") & df["preferred"].ne("")
    if df["code"].duplicated().any():
        raise MasterFormatError("단축코드가 중복되었습니다")
    return df


def load_kospi_master(path: Path) -> pd.DataFrame:
    """저장된 zip 을 읽어 parse_kospi_master 결과를 돌려준다."""
    return parse_kospi_master(read_master_text(path.read_bytes()))


def collect_symbols(master: pd.DataFrame, groups: tuple[str, ...]) -> list[str]:
    """분봉 수집 대상 종목코드. 그룹코드가 groups 안인 6자리 코드, 시가총액 내림차순 (같으면 코드 순)."""
    sel = master[master["group"].isin(groups) & master["code"].str.fullmatch(r"[0-9A-Z]{6}")]
    sel = sel.sort_values(["market_cap", "code"], ascending=[False, True], kind="stable")
    return sel["code"].tolist()
