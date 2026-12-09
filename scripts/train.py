"""학습 모듈 진입점 (모듈 2). KIS 를 부르지 않는다 (DB 와 학습 폴더만 읽고 쓴다). 수집과 함께 돌려도 된다.

순서
  conda run -n ai_dev python scripts/train.py dataset            # 달마다 피처·라벨 캐시 (바뀐 달만 다시 만든다)
  conda run -n ai_dev python scripts/train.py run --mode A       # 방식 A 워크포워드 + 백테스트 → train_runs 기록
  conda run -n ai_dev python scripts/train.py run --mode B
  conda run -n ai_dev python scripts/train.py run --mode C
  conda run -n ai_dev python scripts/train.py compare            # 방식별 최근 실행 지표를 나란히
  conda run -n ai_dev python scripts/train.py holdout --run <id> # 고른 실행으로 최종 시험 구간을 한 번만 평가

공통 규칙
- 최종 시험 구간(train.yaml walk_forward.holdout_days)은 run 에서 쓰지 않는다. holdout 은 데이터셋 설정마다 한 번만 된다
- 로그: <데이터 루트>/logs/train.log
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    # 패키지를 설치하지 않고 저장소 src/ 를 바로 import 한다
    sys.path.insert(0, str(SRC))

from mps.common.config import load_market, load_paths  # noqa: E402
from mps.common.costs import load_costs  # noqa: E402
from mps.common.log import setup_logging  # noqa: E402
from mps.store import Store, open_store  # noqa: E402
from mps.train.candidates import MODES  # noqa: E402
from mps.train.data import session_slots  # noqa: E402
from mps.train.dataset import build_dataset, label_summary, load_dataset, settings_hash  # noqa: E402
from mps.train.pipeline import RunResult, evaluate_holdout, evaluate_mode  # noqa: E402
from mps.train.settings import load_strategy, load_train_settings  # noqa: E402

log = logging.getLogger("train")

# compare 에 보여 줄 지표 (이름, 표시 형식)
_SHOWN: tuple[tuple[str, str], ...] = (
    ("trades", "{:.0f}"), ("net_pnl", "{:,.0f}원"), ("return_rate", "{:.2%}"), ("win_rate", "{:.1%}"),
    ("profit_factor", "{:.2f}"), ("max_drawdown_rate", "{:.2%}"), ("sharpe", "{:.2f}"), ("auc", "{:.3f}"),
    ("avg_net_ret", "{:.3%}"), ("candidates_per_day", "{:.0f}"), ("label_win_rate", "{:.1%}"),
)


def cmd_dataset(args: argparse.Namespace, store: Store) -> int:
    paths, strategy, costs, settings = load_paths(), load_strategy(), load_costs(), load_train_settings()
    days = store.daily_bars.trading_days(settings.data.calendar_symbol)
    minute_days = [day for day, _ in store.minute_bars.day_counts()]
    if not minute_days:
        print("분봉이 없습니다. collect.py minute 을 먼저 실행하세요")
        return 1
    start = args.start or minute_days[0]
    end = args.end or min(minute_days[-1], days[-1])
    results = build_dataset(store, paths.train_dir, load_market(), strategy, costs, settings, start, end,
                            force=args.force)
    for result in results:
        line = f"{result.month}: {result.status}, {result.rows:,}행"
        if result.status == "built":
            line += (f", {result.days}거래일, {result.symbols}종목, 뺀 종목·날 {result.dropped_days}, "
                     f"라벨 승률 {result.win_rate:.1%}")
        print(line)
    summary = label_summary(load_dataset(paths.train_dir, start, end))
    print("라벨 요약: " + ", ".join(f"{key} {value:.4g}" for key, value in summary.items()))
    return 0


def cmd_run(args: argparse.Namespace, store: Store) -> int:
    paths, strategy, costs, settings = load_paths(), load_strategy(), load_costs(), load_train_settings()
    dataset = load_dataset(paths.train_dir)
    if dataset.empty:
        print("데이터셋이 없습니다. train.py dataset 을 먼저 실행하세요")
        return 1
    digest = settings_hash(strategy, costs, settings)
    slots = session_slots(load_market())
    modes = MODES if args.mode == "all" else (args.mode,)
    for mode in modes:
        try:
            result = evaluate_mode(store, dataset, digest, mode, strategy, costs, settings, slots,
                                   paths.train_dir / "models", note=args.note)
        except ValueError as e:
            print(f"방식 {mode}: {e}")
            return 1
        _print_result(result)
    return 0


def cmd_compare(args: argparse.Namespace, store: Store) -> int:
    runs = store.train_runs.runs("compare")
    if not runs:
        print("방식 비교 기록이 없습니다. train.py run --mode A|B|C 를 먼저 실행하세요")
        return 1
    latest: dict[str, dict] = {}
    for run in runs:
        latest[run["mode"]] = run
    print(f"시험한 설정 수(누적): {store.train_runs.config_count()}")
    for mode in MODES:
        run = latest.get(mode)
        if run is None:
            print(f"[{mode}] 기록 없음")
            continue
        print(f"[{mode}] {run['run_id']} (시험 구간 {run['data_start']} ~ {run['data_end']}, 분할 {run['n_folds']})")
        print("    " + _metric_line(run["metrics"]))
    return 0


def cmd_holdout(args: argparse.Namespace, store: Store) -> int:
    paths, strategy, costs, settings = load_paths(), load_strategy(), load_costs(), load_train_settings()
    base = next((run for run in store.train_runs.runs("compare") if run["run_id"] == args.run), None)
    if base is None:
        print(f"방식 비교 실행을 찾지 못했습니다: {args.run}")
        return 1
    try:
        result = evaluate_holdout(store, load_dataset(paths.train_dir), settings_hash(strategy, costs, settings),
                                  base, strategy, costs, settings, session_slots(load_market()),
                                  paths.train_dir / "models")
    except ValueError as e:
        print(f"최종 시험을 하지 않았습니다: {e}")
        return 1
    _print_result(result)
    return 0


def _print_result(result: RunResult) -> None:
    message = (f"[{result.mode}] {result.kind} {result.run_id}: 시험 구간 {result.test_start} ~ {result.test_end}, "
               f"분할 {result.n_folds}\n    {_metric_line(result.metrics)}")
    print(message)
    log.info(message)


def _metric_line(metrics: dict) -> str:
    parts = []
    for name, fmt in _SHOWN:
        value = metrics.get(name)
        if isinstance(value, (int, float)):
            parts.append(f"{name} {fmt.format(value)}")
        elif value is not None:
            parts.append(f"{name} {value}")
    return ", ".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    date = dt.date.fromisoformat
    dataset = commands.add_parser("dataset", help="달마다 피처·라벨 캐시 만들기")
    dataset.add_argument("--start", type=date, help="시작 날짜 (기본: 분봉 첫날)")
    dataset.add_argument("--end", type=date, help="끝 날짜 (기본: 분봉 마지막 날)")
    dataset.add_argument("--force", action="store_true", help="설정이 같아도 다시 만든다")
    run = commands.add_parser("run", help="방식 워크포워드 + 백테스트")
    run.add_argument("--mode", choices=[*MODES, "all"], required=True)
    run.add_argument("--note", default="", help="실행 메모")
    commands.add_parser("compare", help="방식별 최근 실행 지표")
    holdout = commands.add_parser("holdout", help="고른 실행으로 최종 시험 구간 평가 (한 번만)")
    holdout.add_argument("--run", required=True, help="방식 비교 실행 id")
    return parser


COMMANDS = {"dataset": cmd_dataset, "run": cmd_run, "compare": cmd_compare, "holdout": cmd_holdout}


def main(argv: Sequence[str] | None = None) -> int:
    """명령 실행. 출력: 종료 코드."""
    args = build_parser().parse_args(argv)
    setup_logging("train", load_paths().logs_dir)
    with open_store() as store:
        return COMMANDS[args.command](args, store)


if __name__ == "__main__":
    sys.exit(main())
