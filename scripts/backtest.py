"""백테스트 진입점 (학습 버전의 표본 외 예측 사용).

예: conda run -n ai_dev python scripts/backtest.py --variant signal --version v1
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from mps.backtest.runner import run_backtest_for_version


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--version", required=True, help="scripts/train.py 가 만든 버전 이름")
    ap.add_argument("--n-configs-tested", type=int, default=1, help="지금까지 시험한 설정 수 (기록용)")
    args = ap.parse_args()
    results = run_backtest_for_version(args.variant, args.version, n_configs_tested=args.n_configs_tested)
    print(json.dumps(results, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
