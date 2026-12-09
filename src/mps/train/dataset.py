"""데이터셋 캐시: 달마다 (피처 + 라벨) 표를 만들어 <학습 폴더>/dataset/YYYY-MM.parquet 로 둔다.

- 읽는 테이블: minute_bars, daily_bars, universe_members, instruments (data.py 를 거쳐 읽기만 한다)
- 쓰는 파일: <paths.train_dir>/dataset/YYYY-MM.parquet, manifest.json (DB 에는 쓰지 않는다. 원본에서 다시 만들 수 있다)
- 행: 그 달 학습 종목군 종목의 "후보가 될 수 있는 결정 칸" = 결정 시간 안의 솎음 간격 칸 ∪ 규칙 신호 칸
  - 모든 칸이 아니라 이 칸만 두는 이유: 후보 방식 A·B·C 가 고를 수 있는 칸이 이것뿐이고 양이 약 1/5 로 준다
  - 어느 방식이 어느 행을 쓰는지는 candidates.py 가 정한다
- 표본 종목: 그 달 학습 종목군(전월까지 정보로 고름). 맥락 종목은 피처 계산에만 쓰고 행으로 두지 않는다
- 다시 만들기: 설정(strategy·costs·train 의 data/candidates)이나 DATASET_VERSION 이 바뀌었거나,
  그 달 거래일이 늘었거나(진행 중인 달), 그 달 분봉 (종목, 날) 수가 달라졌으면(백필로 늘어남) 다시 만든다
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mps.common.config import Market
from mps.common.costs import Costs
from mps.store import Store
from mps.train.data import daily_stats, load_bars, session_slots, trading_days, universe_pairs
from mps.train.features import SIGNAL_COLUMNS, compute_features
from mps.train.labels import LABEL_COLUMNS, decision_window, label_decisions
from mps.train.settings import Strategy, TrainSettings

log = logging.getLogger(__name__)

# 피처·라벨 계산 코드를 바꿨는데 설정은 그대로일 때 올려서 캐시를 다시 만들게 한다
DATASET_VERSION = 1
# 일봉 통계(ATR·이동평균)를 구하려고 그 달 첫날보다 앞서 읽는 달력 일 수 (20거래일 창 + 여유)
DAILY_MARGIN_DAYS = 60
MANIFEST = "manifest.json"


@dataclass
class MonthResult:
    """한 달 만들기 결과."""

    month: str
    status: str          # built | skipped | empty
    rows: int = 0
    days: int = 0
    symbols: int = 0
    dropped_days: int = 0
    win_rate: float = float("nan")


def settings_hash(strategy: Strategy, costs: Costs, settings: TrainSettings) -> str:
    """데이터셋 내용을 정하는 설정의 해시 (짧은 16자리). 모델·검증·백테스트 설정은 넣지 않는다."""
    payload = {"version": DATASET_VERSION, "strategy": asdict(strategy), "costs": asdict(costs),
               "data": asdict(settings.data), "candidates": asdict(settings.candidates)}
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def dataset_dir(train_dir: Path) -> Path:
    return train_dir / "dataset"


def read_manifest(train_dir: Path) -> dict[str, dict]:
    path = dataset_dir(train_dir) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write_manifest(train_dir: Path, manifest: dict[str, dict]) -> None:
    path = dataset_dir(train_dir) / MANIFEST
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def build_dataset(store: Store, train_dir: Path, market: Market, strategy: Strategy, costs: Costs,
                  settings: TrainSettings, start: dt.date, end: dt.date, force: bool = False) -> list[MonthResult]:
    """start~end 가 걸친 달마다 캐시를 만든다 (이미 같은 설정·같은 거래일로 만든 달은 건너뛴다).

    출력: 달마다 MonthResult. 학습 종목군이 없는 달은 status=empty
    """
    out_dir = dataset_dir(train_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = settings_hash(strategy, costs, settings)
    manifest = read_manifest(train_dir)
    universe = universe_pairs(store, settings.data.include_preferred)
    # 날짜별 분봉 종목 수: 백필로 분봉이 늘어난 달을 알아채려고 쓴다
    minute_pairs = dict(store.minute_bars.day_counts())
    all_days = trading_days(store, settings.data.calendar_symbol, start - dt.timedelta(days=10), end)
    results: list[MonthResult] = []
    for year, month in sorted({(day.year, day.month) for day in all_days if start <= day <= end}):
        key = f"{year:04d}-{month:02d}"
        month_days = [day for day in all_days if (day.year, day.month) == (year, month) and start <= day <= end]
        entry = manifest.get(key)
        pairs = sum(minute_pairs.get(day, 0) for day in month_days)
        if (not force and entry and entry["hash"] == digest and entry["last_day"] == month_days[-1].isoformat()
                and entry["first_day"] == month_days[0].isoformat() and entry.get("minute_pairs") == pairs
                and (out_dir / f"{key}.parquet").is_file()):
            results.append(MonthResult(key, "skipped", entry["rows"], len(month_days)))
            continue
        members = universe[(universe["year"] == year) & (universe["month"] == month)]["symbol"].tolist()
        if not members:
            results.append(MonthResult(key, "empty"))
            log.info("데이터셋 %s: 학습 종목군이 없어 건너뜀", key)
            continue
        previous = [day for day in all_days if day < month_days[0]]
        # 첫날 전일 종가가 필요하다. 그 전 거래일이 없으면(데이터 시작) 첫날은 빠진다
        days = ([previous[-1]] if previous else []) + month_days
        frame, result = build_month(store, market, strategy, costs, settings, members, days)
        result.month = key
        if frame.empty:
            result.status = "empty"
        else:
            frame.to_parquet(out_dir / f"{key}.parquet", index=False)
            manifest[key] = {"hash": digest, "first_day": month_days[0].isoformat(),
                             "last_day": month_days[-1].isoformat(), "rows": len(frame), "minute_pairs": pairs,
                             "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            _write_manifest(train_dir, manifest)
        results.append(result)
        log.info("데이터셋 %s: %s, %d행, %d거래일, %d종목, 뺀 종목·날 %d, 라벨 승률 %.3f", key, result.status,
                 result.rows, result.days, result.symbols, result.dropped_days, result.win_rate)
    return results


def build_month(store: Store, market: Market, strategy: Strategy, costs: Costs, settings: TrainSettings,
                members: list[str], days: list[dt.date]) -> tuple[pd.DataFrame, MonthResult]:
    """한 달(days, 첫날은 전일 종가 용도)의 피처 + 라벨 표.

    출력: (행 = 학습 종목군 종목의 후보 가능 결정 칸, MonthResult)
    """
    slots = session_slots(market)
    context = strategy.features.context_symbol
    symbols = list(dict.fromkeys([*members, context]))
    result = MonthResult("", "built")
    bars, report = load_bars(store, symbols, days, market, costs.price_limit_rate)
    result.dropped_days = report.no_prev_close + report.gap
    if bars.empty:
        return pd.DataFrame(), result
    daily = store.daily_bars.read_frame(symbols, days[0] - dt.timedelta(days=DAILY_MARGIN_DAYS), days[-1])
    stats = daily_stats(daily, strategy.features.daily_atr_window, strategy.features.daily_ma_window)
    features = compute_features(bars, stats, strategy)
    first, last = decision_window(slots, strategy)
    in_window = features["slot"].between(first, last)
    on_grid = ((features["slot"] - first) % settings.candidates.stride_minutes) == 0
    signal = (features[list(SIGNAL_COLUMNS)] > 0).any(axis=1)
    member = features["symbol"].isin(set(members))
    rows = features[in_window & (on_grid | signal) & member].copy()
    rows["on_grid"] = on_grid[rows.index].to_numpy()
    labels = label_decisions(bars, stats, rows[["symbol", "date", "slot"]], slots, strategy, costs)
    frame = rows.merge(labels, on=["symbol", "date", "slot"], how="inner")
    frame = frame.sort_values(["date", "slot", "symbol"]).reset_index(drop=True)
    result.rows = len(frame)
    result.days = int(frame["date"].nunique()) if len(frame) else 0
    result.symbols = int(frame["symbol"].nunique()) if len(frame) else 0
    result.win_rate = float(frame["label"].mean()) if len(frame) else float("nan")
    return frame, result


def load_dataset(train_dir: Path, start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
    """캐시를 읽어 하나로 합친다 (날짜·칸·종목 순). 없으면 빈 표."""
    out_dir = dataset_dir(train_dir)
    frames = []
    for path in sorted(out_dir.glob("*.parquet")):
        year, month = (int(part) for part in path.stem.split("-"))
        month_first, month_last = dt.date(year, month, 1), dt.date(year + month // 12, month % 12 + 1, 1)
        if (end is not None and month_first > end) or (start is not None and month_last <= start):
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=["symbol", "date", "slot", *LABEL_COLUMNS])
    frame = pd.concat(frames, ignore_index=True)
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    if start is not None:
        frame = frame[frame["date"] >= start]
    if end is not None:
        frame = frame[frame["date"] <= end]
    return frame.sort_values(["date", "slot", "symbol"]).reset_index(drop=True)


def label_summary(frame: pd.DataFrame) -> dict[str, float]:
    """라벨 분포 요약 (보고용): 행 수, 승률, 평균·중앙 순수익률, 청산 사유 비율."""
    if frame.empty:
        return {"rows": 0}
    summary: dict[str, float] = {"rows": float(len(frame)), "win_rate": float(frame["label"].mean()),
                                 "mean_net_ret": float(frame["net_ret"].mean()),
                                 "median_net_ret": float(np.median(frame["net_ret"]))}
    for reason, share in frame["exit_reason"].value_counts(normalize=True).items():
        summary[f"exit_{reason}"] = float(share)
    return summary
