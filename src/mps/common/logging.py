"""로깅 설정. 로그 시각은 KST 로 찍고, 파일은 데이터 루트 logs/ 아래에 쓴다."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from mps.common.timeutil import KST, from_epoch_ns

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class KstFormatter(logging.Formatter):
    """asctime 을 KST ISO 형식(+09:00)으로 찍는 포매터."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        t = from_epoch_ns(int(record.created * 1_000_000_000)).astimezone(KST)
        return t.strftime(datefmt) if datefmt else t.isoformat(timespec="milliseconds")


def setup_logging(name: str, log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """루트 로거에 콘솔(및 선택적 파일) 핸들러를 붙이고 name 로거를 반환한다.

    입력: name (로그 파일 이름에도 쓴다), log_dir (None 이면 콘솔만), level
    출력: logging.Logger
    여러 번 불러도 핸들러가 중복되지 않는다.
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = KstFormatter(_FORMAT)
    if not any(getattr(h, "_mps", False) for h in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        console._mps = True  # type: ignore[attr-defined]
        root.addHandler(console)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = (log_dir / f"{name}.log").resolve()
        if not any(getattr(h, "baseFilename", None) == str(path) for h in root.handlers):
            fh = logging.FileHandler(path, encoding="utf-8")
            fh.setFormatter(formatter)
            root.addHandler(fh)
    return logging.getLogger(name)
