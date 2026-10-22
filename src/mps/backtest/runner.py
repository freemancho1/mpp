"""학습 산출물(표본 외 예측)로 백테스트를 실행하고 결과를 저장한다.

- 메타 모델 백테스트: 워크포워드 검증 구간의 표본 외 예측만 쓴다 (학습에 쓴 날은 시뮬레이션하지 않는다)
- 기준선: 같은 날들에서 모든 셋업 후보를 승인한다고 보고 같은 규칙으로 돌린다 (메타 판단 효과 비교용)
결과: backtests/<run_id>/{summary.json, trades_meta.parquet, trades_baseline.parquet}
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from mps.backtest.metrics import summarize
from mps.backtest.simulator import run_backtest
from mps.common.calendar import TradingCalendar
from mps.common.config import SYNTHETIC, load_costs, load_paths, load_risk_limits, load_strategy, load_symbols
from mps.models.training import new_version


def run_backtest_for_version(
    variant: str,
    version: str,
    config_dir: Path | None = None,
    run_id: str | None = None,
    n_configs_tested: int = 1,
) -> dict[str, object]:
    """학습 버전 version 의 표본 외 예측으로 백테스트한다.

    출력: {"meta": 지표, "baseline": 지표, "run_id", "path"}
    """
    paths = load_paths(config_dir, dataset=SYNTHETIC, variant=variant)
    calendar = TradingCalendar.from_config(config_dir)
    strategy = load_strategy(config_dir)
    costs = load_costs(config_dir)
    limits = load_risk_limits(config_dir)
    symbols = [symbol.code for symbol in load_symbols(config_dir)]
    run_id = run_id or f"{version}-{new_version()}"

    features = pd.read_parquet(paths["features"] / version / "features.parquet")
    oos = pd.read_parquet(paths["models"] / version / "oos_predictions.parquet")
    out_dir = paths["backtests"] / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    no_kill_switch = out_dir / "NO_KILL_SWITCH_IN_BACKTEST"  # 존재하지 않는 경로: 백테스트에는 긴급 정지가 없다

    results: dict[str, object] = {"run_id": run_id, "path": str(out_dir)}
    # meta: 모델이 승인한 후보만 / baseline: 모든 셋업 후보 승인 (모델이 무엇을 더했는지 비교)
    for name in ("meta", "baseline"):
        all_trades, all_days, all_unrealized = [], [], []
        for symbol in symbols:
            symbol_features = features[features["symbol"] == symbol]
            daily = pd.read_parquet(paths["bars"] / symbol / "daily.parquet")
            candidates = oos[oos["symbol"] == symbol].copy()
            # 이벤트 row 는 전체 피처 기준 위치다. 종목별 피처 안의 위치로 바꾼다
            position_in_symbol = {original: index for index, original in enumerate(symbol_features.index)}
            candidates["row"] = candidates["row"].map(position_in_symbol).astype(int)
            if name == "baseline":
                # 모든 후보가 기준을 넘도록 만든다 (리스크 한도·수량 규칙은 그대로 적용된다)
                candidates["p_win"], candidates["exp_ret"] = 1.0, 1.0
            # 검증 구간은 연속이므로 첫·마지막 표본 외 날짜 사이의 모든 거래일을 시뮬레이션한다 (후보 없는 날 포함)
            feature_days = pd.to_datetime(symbol_features["day"]).drop_duplicates()
            candidate_days = pd.to_datetime(candidates["day"])
            days = (sorted(feature_days[(feature_days >= candidate_days.min())
                                        & (feature_days <= candidate_days.max())])
                    if len(candidate_days) else [])
            result = run_backtest(symbol_features, candidates, daily, strategy, costs, limits, calendar,
                                  no_kill_switch, days=list(days))
            all_trades.append(result.trades)
            all_days.extend(result.days)
            all_unrealized.append(result.unrealized)
        trades = pd.concat(all_trades, ignore_index=True)
        trades.to_parquet(out_dir / f"trades_{name}.parquet", index=False)
        # 종목별 평가손익을 날짜별로 더한다 (여러 종목을 하나의 계좌로 본다)
        unrealized = pd.concat(all_unrealized).groupby(level=0).sum() if all_unrealized else None
        results[name] = summarize(trades, sorted(set(all_days)), limits.trading_capital, n_configs_tested,
                                  unrealized)

    with (out_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=1, default=str)
    return results
