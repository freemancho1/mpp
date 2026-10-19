"""메타 모델 학습 진입점 (워크포워드 검증 + 최종 모델 저장).

예: conda run -n ai_dev python scripts/train.py --variant signal
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from mps.models.training import run_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="default", help="synthetic/ 아래 실행별 폴더 이름")
    ap.add_argument("--version", default=None, help="산출물 버전 이름 (기본: KST 시각)")
    args = ap.parse_args()
    print(json.dumps(run_training(args.variant, version=args.version), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
