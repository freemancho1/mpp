"""가상 데이터 파이프라인 전체 실행: 생성 → 학습(워크포워드) → 백테스트 → 엔진 리플레이.

예: conda run -n ai_dev python scripts/run_pipeline.py --variant signal
    conda run -n ai_dev python scripts/run_pipeline.py --variant nosignal --signal-strength 0

결과는 <데이터 루트>/synthetic/<variant>/ 아래에만 쓴다. 같은 variant 를 다시 쓰면 생성 단계에서 멈춘다
(추가 전용). 이 결과는 파이프라인 검증용이며 실전 성과와 무관하다.
"""

from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401

from mps.backtest.runner import run_backtest_for_version
from mps.collect.synthetic import run_generation
from mps.common.logging import setup_logging
from mps.engine.replay import run_replay
from mps.models.training import run_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="default")
    ap.add_argument("--signal-strength", type=float, default=None, help="기본: synthetic.yaml")
    ap.add_argument("--n-days", type=int, default=None, help="기본: synthetic.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--skip-replay", action="store_true", help="엔진 리플레이 생략")
    ap.add_argument("--replay-days", type=int, default=5, help="엔진 리플레이 거래일 수 (마지막 날까지 연속)")
    args = ap.parse_args()
    log = setup_logging("pipeline")

    overrides = {k: v for k, v in {"signal_strength": args.signal_strength, "n_days": args.n_days,
                                   "seed": args.seed}.items() if v is not None}
    log.info("1/4 가상 데이터 생성: %s %s", args.variant, overrides)
    gen = run_generation(args.variant, **overrides)
    log.info("2/4 학습·워크포워드 검증")
    train = run_training(args.variant, version=args.version)
    log.info("3/4 백테스트")
    bt = run_backtest_for_version(args.variant, args.version)
    out: dict[str, object] = {"generation": gen, "training": train,
                              "backtest": {"meta": bt["meta"], "baseline": bt["baseline"], "path": bt["path"]}}
    if not args.skip_replay:
        log.info("4/4 엔진 리플레이 (마지막 %d거래일)", args.replay_days)
        rp = run_replay(args.variant, args.version, n_days=args.replay_days)
        out["replay"] = {k: rp[k] for k in ("days", "n_signals", "n_approved", "net_pnl", "open_positions",
                                            "ledger")} | {"n_trades": len(rp["trades"])}  # type: ignore[arg-type]
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
