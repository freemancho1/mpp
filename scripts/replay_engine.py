"""실시간 엔진 리플레이 진입점 (모의 브로커, paper 모드 전용).

예: conda run -n ai_dev python scripts/replay_engine.py --variant signal --version v1 --day 2025-12-30
    conda run -n ai_dev python scripts/replay_engine.py --variant signal --version v1 --days 20  (마지막 20거래일 연속)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import _bootstrap  # noqa: F401

from mps.common.logging import setup_logging
from mps.engine.replay import run_replay


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--version", required=True)
    ap.add_argument("--day", default=None, help="YYYY-MM-DD (기본: 마지막 거래일)")
    ap.add_argument("--days", type=int, default=1, help="--day 까지 이어서 돌릴 거래일 수 (보유 포지션 이월)")
    ap.add_argument("--speed", type=float, default=None, help="재생 배속 (기본: 대기 없이 최대 속도)")
    args = ap.parse_args()
    setup_logging("replay")
    day = dt.date.fromisoformat(args.day) if args.day else None
    summary = run_replay(args.variant, args.version, day, speed=args.speed, n_days=args.days)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
