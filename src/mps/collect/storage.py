"""raw 데이터 추가 전용(append-only) Parquet 저장소.

레이아웃: <base_dir>/<symbol>/<YYYY-MM-DD>/part-<NNNNN>.parquet
- 쓰기는 항상 새 part 파일을 만드는 방식이다. 기존 파일은 열어서 고치거나 덮어쓰지 않는다
- 파일은 임시 파일에 다 쓴 뒤 하드 링크로 최종 이름을 붙인다. 같은 이름이 있으면 실패하고(덮어쓰지 않음),
  쓰는 도중 끊겨도 반쯤 쓴 part 파일이 남지 않는다
- 이 모듈에는 삭제 기능을 두지 않는다
"""

from __future__ import annotations

import datetime as dt
import io
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_PART_PREFIX = "part-"
_PART_SUFFIX = ".parquet"
_TMP_PREFIX = ".tmp-"  # 쓰는 중인 임시 파일. part 목록에 잡히지 않는다


class AppendOnlyError(RuntimeError):
    """기존 파일을 덮어쓰려 할 때 발생한다."""


def day_dir(base_dir: Path, symbol: str, day: dt.date) -> Path:
    """종목·일자 폴더 경로."""
    return base_dir / symbol / day.isoformat()


def _parts(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.name.startswith(_PART_PREFIX) and p.suffix == _PART_SUFFIX)


def append_part(df: pd.DataFrame, base_dir: Path, symbol: str, day: dt.date) -> Path:
    """df 를 새 part 파일로 추가한다 (종목·일자 레이아웃).

    입력: df (스키마 검증을 마친 DataFrame), base_dir (예: raw/ticks), symbol, day (KST 날짜)
    출력: 만든 파일 경로
    같은 이름 파일이 이미 있으면 AppendOnlyError (덮어쓰지 않는다).
    """
    return _append_to_folder(df, day_dir(base_dir, symbol, day))


def _append_to_folder(df: pd.DataFrame, folder: Path) -> Path:
    if df.empty:
        raise ValueError("빈 DataFrame 은 저장하지 않습니다")
    folder.mkdir(parents=True, exist_ok=True)
    existing = _parts(folder)
    seq = int(existing[-1].stem[len(_PART_PREFIX):]) + 1 if existing else 0
    path = folder / f"{_PART_PREFIX}{seq:05d}{_PART_SUFFIX}"

    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    tmp = folder / f"{_TMP_PREFIX}{path.name}.{os.getpid()}"
    with tmp.open("wb") as f:
        f.write(buf.getvalue())
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError as e:
        raise AppendOnlyError(f"이미 있는 파일입니다 (덮어쓰지 않음): {path}") from e
    finally:
        tmp.unlink()
    return path


def has_day(base_dir: Path, symbol: str, day: dt.date) -> bool:
    """종목·일자 데이터가 하나라도 있으면 True."""
    return bool(_parts(day_dir(base_dir, symbol, day)))


def read_day(base_dir: Path, symbol: str, day: dt.date) -> pd.DataFrame:
    """종목·일자의 모든 part 를 순서대로 이어 붙여 읽는다. ts 기준 안정 정렬한다. 없으면 빈 DataFrame."""
    parts = _parts(day_dir(base_dir, symbol, day))
    if not parts:
        return pd.DataFrame()
    df = pd.concat([pq.read_table(p).to_pandas() for p in parts], ignore_index=True)
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def list_days(base_dir: Path, symbol: str) -> list[dt.date]:
    """저장된 일자 목록 (오름차순)."""
    folder = base_dir / symbol
    if not folder.is_dir():
        return []
    days = []
    for p in folder.iterdir():
        try:
            d = dt.date.fromisoformat(p.name)
        except ValueError:
            continue
        if _parts(p):
            days.append(d)
    return sorted(days)


# ----- 날짜 레이아웃: <base_dir>/<YYYY-MM-DD>/part-<NNNNN>.parquet, part 하나에 여러 종목 (symbol 컬럼) -----

def date_dir(base_dir: Path, day: dt.date) -> Path:
    """날짜 폴더 경로 (여러 종목을 묶어 저장하는 레이아웃)."""
    return base_dir / day.isoformat()


def append_date_part(df: pd.DataFrame, base_dir: Path, day: dt.date) -> Path:
    """여러 종목을 담은 df 를 날짜 폴더에 새 part 로 추가한다. df 에 symbol 컬럼이 있어야 한다."""
    if "symbol" not in df.columns:
        raise ValueError("날짜 레이아웃 part 에는 symbol 컬럼이 있어야 합니다")
    return _append_to_folder(df, date_dir(base_dir, day))


def date_parts(base_dir: Path, day: dt.date) -> list[Path]:
    """그 날짜 폴더의 part 파일 목록 (이름 순)."""
    return _parts(date_dir(base_dir, day))


def date_symbols(base_dir: Path, day: dt.date) -> set[str]:
    """그 날짜 폴더에 저장된 종목 집합 (symbol 컬럼만 읽는다)."""
    out: set[str] = set()
    for p in _parts(date_dir(base_dir, day)):
        out.update(pq.read_table(p, columns=["symbol"]).column("symbol").to_pylist())
    return out


def read_date(base_dir: Path, day: dt.date, symbols: list[str] | None = None) -> pd.DataFrame:
    """그 날짜의 모든 part 를 이어 붙여 읽는다. symbols 를 주면 그 종목만. (symbol, ts) 순 정렬. 없으면 빈 DataFrame."""
    parts = _parts(date_dir(base_dir, day))
    if not parts:
        return pd.DataFrame()
    filters = [("symbol", "in", symbols)] if symbols else None
    df = pd.concat([pq.read_table(p, filters=filters).to_pandas() for p in parts], ignore_index=True)
    return df.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)


def list_dates(base_dir: Path) -> list[dt.date]:
    """날짜 레이아웃에서 part 가 있는 날짜 목록 (오름차순)."""
    if not base_dir.is_dir():
        return []
    days = []
    for p in base_dir.iterdir():
        try:
            d = dt.date.fromisoformat(p.name)
        except ValueError:
            continue
        if _parts(p):
            days.append(d)
    return sorted(days)
