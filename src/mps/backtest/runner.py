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
    symbols = [s.code for s in load_symbols(config_dir)]
    run_id = run_id or f"{version}-{new_version()}"

    features = pd.read_parquet(paths["features"] / version / "features.parquet")
    oos = pd.read_parquet(paths["models"] / version / "oos_predictions.parquet")
    out_dir = paths["backtests"] / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    kill = out_dir / "NO_KILL_SWITCH_IN_BACKTEST"  # 존재하지 않는 경로: 백테스트에는 긴급 정지가 없다

    results: dict[str, object] = {"run_id": run_id, "path": str(out_dir)}
    for name in ("meta", "baseline"):
        trades_all, days_all, unreal_all = [], [], []
        for s in symbols:
            fs = features[features["symbol"] == s]
            daily = pd.read_parquet(paths["bars"] / s / "daily.parquet")
            cands = oos[oos["symbol"] == s].copy()
            # 이벤트 row 는 전체 피처 기준 위치다. 종목별 피처 안의 위치로 바꾼다
            pos = {orig: i for i, orig in enumerate(fs.index)}
            cands["row"] = cands["row"].map(pos).astype(int)
            if name == "baseline":
                cands["p_win"], cands["exp_ret"] = 1.0, 1.0
            # 검증 구간은 연속이므로 첫·마지막 표본 외 날짜 사이의 모든 거래일을 시뮬레이션한다 (후보 없는 날 포함)
            fdays = pd.to_datetime(fs["day"]).drop_duplicates()
            cdays = pd.to_datetime(cands["day"])
            days = sorted(fdays[(fdays >= cdays.min()) & (fdays <= cdays.max())]) if len(cdays) else []
            res = run_backtest(fs, cands, daily, strategy, costs, limits, calendar, kill, days=list(days))
            trades_all.append(res.trades)
            days_all.extend(res.days)
            unreal_all.append(res.unrealized)
        trades = pd.concat(trades_all, ignore_index=True)
        trades.to_parquet(out_dir / f"trades_{name}.parquet", index=False)
        unreal = pd.concat(unreal_all).groupby(level=0).sum() if unreal_all else None
        results[name] = summarize(trades, sorted(set(days_all)), limits.trading_capital, n_configs_tested, unreal)

    with (out_dir / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    return results
