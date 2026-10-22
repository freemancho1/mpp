"""가상 체결·호가 데이터 생성 진입점.

예: conda run -n ai_dev python scripts/gen_synthetic.py --variant signal
    conda run -n ai_dev python scripts/gen_synthetic.py --variant nosignal --signal-strength 0

결과는 <데이터 루트>/synthetic/<variant>/raw/ 아래에만 쓴다. 이미 데이터가 있는 일자가 있으면
덮어쓰지 않고 중단한다 (새 variant 이름을 쓴다).
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from mps.collect.synthetic import run_generation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="default", help="synthetic/ 아래 실행별 폴더 이름")
    ap.add_argument("--n-days", type=int, default=None, help="생성 거래일 수 (기본: synthetic.yaml)")
    ap.add_argument("--signal-strength", type=float, default=None, help="예측 신호 강도 (0 이면 신호 없음)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    # 명령줄로 준 값만 synthetic.yaml 위에 덮어쓴다 (None 은 "주지 않음")
    given = {"n_days": args.n_days, "signal_strength": args.signal_strength, "seed": args.seed}
    overrides = {key: value for key, value in given.items() if value is not None}
    summary = run_generation(args.variant, **overrides)
    print(summary)


if __name__ == "__main__":
    main()
