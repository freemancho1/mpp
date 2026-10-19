"""scripts/ 실행 시 저장소 src/ 를 import 경로에 넣는다 (패키지 설치 없이 실행하기 위함)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
