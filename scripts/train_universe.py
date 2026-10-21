"""학습 종목군 KIS 분봉으로 진입 모델(HGB 기준선) 워크포워드 학습 (실데이터).

예: conda run -n ai_dev python scripts/train_universe.py
    conda run -n ai_dev python scripts/train_universe.py --placebo           # 위약: 라벨을 섞어 AUC ≈ 0.5 확인
    conda run -n ai_dev python scripts/train_universe.py --train-days 10 --test-days 5   # 데이터가 적을 때 확인용

- 결과: 데이터 루트 features/<버전>/, models/<버전>/ (summary.json, folds.json, oos_predictions.parquet, final/)
- 분봉 백필이 도는 중에도 돌릴 수 있다 (로컬 파일만 읽는다). 백필이 끝나기 전 결과는 파이프라인 확인용이다
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from mps.common.config import load_paths
from mps.common.logging import setup_logging
from mps.models.universe_training import run_universe_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", help="universe·일봉 스냅숏 날짜 (기본: 가장 최근)")
    ap.add_argument("--version", help="산출물 버전 이름 (기본: KST 시각)")
    ap.add_argument("--placebo", action="store_true", help="라벨을 섞은 위약 실행")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-days", type=int, help="워크포워드 학습 거래일 수 덮어쓰기")
    ap.add_argument("--test-days", type=int, help="워크포워드 검증 거래일 수 덮어쓰기")
    ap.add_argument("--n-configs-tested", type=int, default=1, help="이 결과까지 시험한 설정 수 (기록용)")
    args = ap.parse_args()
    setup_logging("train_universe", load_paths()["logs"])
    summary = run_universe_training(args.snapshot, args.version, args.placebo, args.seed, args.train_days,
                                    args.test_days, args.n_configs_tested)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
