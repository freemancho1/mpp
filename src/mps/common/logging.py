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
        # record.created 는 epoch 초(실수). KST aware 시각으로 바꿔 +09:00 이 찍히게 한다
        created = from_epoch_ns(int(record.created * 1_000_000_000)).astimezone(KST)
        return created.strftime(datefmt) if datefmt else created.isoformat(timespec="milliseconds")


def setup_logging(name: str, log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """루트 로거에 콘솔(및 선택적 파일) 핸들러를 붙이고 name 로거를 반환한다.

    입력: name (로그 파일 이름에도 쓴다), log_dir (None 이면 콘솔만), level
    출력: logging.Logger
    여러 번 불러도 핸들러가 중복되지 않는다.
    """
    root = logging.getLogger()
    root.setLevel(level)
    formatter = KstFormatter(_FORMAT)
    # 콘솔 핸들러는 하나만 (노트북에서 여러 번 불러도 같은 줄이 두 번 찍히지 않게 표시를 달아 둔다)
    if not any(getattr(handler, "_mps", False) for handler in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(formatter)
        console._mps = True  # type: ignore[attr-defined]
        root.addHandler(console)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = (log_dir / f"{name}.log").resolve()
        # 같은 파일에 대한 핸들러가 이미 있으면 다시 붙이지 않는다
        if not any(getattr(handler, "baseFilename", None) == str(path) for handler in root.handlers):
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
    return logging.getLogger(name)
