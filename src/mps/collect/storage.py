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
    """df 를 새 part 파일로 추가한다.

    입력: df (스키마 검증을 마친 DataFrame), base_dir (예: raw/ticks), symbol, day (KST 날짜)
    출력: 만든 파일 경로
    같은 이름 파일이 이미 있으면 AppendOnlyError (덮어쓰지 않는다).
    """
    if df.empty:
        raise ValueError("빈 DataFrame 은 저장하지 않습니다")
    folder = day_dir(base_dir, symbol, day)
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
