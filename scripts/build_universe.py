"""월별 학습 종목군과 분봉 수집 대상(합집합) 만들기.

예: conda run -n ai_dev python scripts/build_universe.py --start 2025-10-01

- 입력: 가장 최근 일봉 스냅숏 raw/daily/<날짜>/, 같은 날(또는 가장 최근) 종목 마스터 raw/listing/
- 출력: universe/<스냅숏 날짜>/monthly.csv (month,symbol,rank,avg_value), union.txt (수집 대상, 최고 순위 순)
- 분봉 수집: collect_minute.py --symbols-file <universe/.../union.txt>
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys

import _bootstrap  # noqa: F401

from mps.collect import kis_master
from mps.collect import storage
from mps.collect import universe
from mps.common.config import load_paths
from mps.common.logging import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True, help="첫 달 (이 날짜 이후 첫 거래일부터)")
    ap.add_argument("--snapshot", type=dt.date.fromisoformat, help="일봉 스냅숏 날짜 (기본: 가장 최근)")
    args = ap.parse_args()
    paths = load_paths()
    log = setup_logging("build_universe", paths["logs"])

    # 1) 일봉 스냅숏 고르기 (기본: 가장 최근에 받은 것)
    snapshots = storage.list_dates(paths["raw_daily"])
    if not snapshots:
        sys.exit("일봉 스냅숏이 없습니다 (collect_daily.py 먼저)")
    snapshot = args.snapshot or snapshots[-1]
    daily = storage.read_date(paths["raw_daily"], snapshot)
    # 2) 그 스냅숏 이전에 받은 종목 마스터 중 가장 최근 것 (우선주 판별용)
    listing_days = [day for day in (dt.date.fromisoformat(path.parent.name)
                                    for path in paths["raw_listing"].glob("*/" + kis_master.KOSPI_ZIP_NAME))
                    if day <= snapshot]
    if not listing_days:
        sys.exit("종목 마스터가 없습니다")
    master = kis_master.load_kospi_master(kis_master.master_path(paths["raw_listing"], max(listing_days)))
    preferred = set(master.loc[master["is_preferred"], "code"])

    # 3) 매월 첫 거래일마다 그 전날까지의 일봉으로 거래대금 상위 종목군을 고른다
    settings = universe.load_universe_settings()
    trading_days = universe.trading_days_from_daily(daily)
    months = universe.month_first_days(trading_days, args.start, snapshot)
    monthly = universe.monthly_universe(daily, months, settings, preferred)
    # 4) 분봉 수집 대상 = 기간 중 한 번이라도 종목군에 든 종목 (+ 시장 맥락 종목)
    union = universe.union_symbols(monthly, settings.extra_minute_symbols)
    # 결과는 raw 가 아니라 파생 데이터라 같은 스냅숏으로 다시 만들면 갱신된다
    out_dir = paths["universe"] / snapshot.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_dir / "monthly.csv", index=False)
    (out_dir / "union.txt").write_text("\n".join(union) + "\n", encoding="utf-8")
    log.info("일봉 %d종목, 달 %d개 (%s~%s), 월별 %d종목, 합집합 %d종목 → %s", daily["symbol"].nunique(),
             len(months), months[0] if months else "-", months[-1] if months else "-", settings.top_n,
             len(union), out_dir)


if __name__ == "__main__":
    main()
