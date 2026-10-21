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

from mps.collect import kis_master as kmst
from mps.collect import storage
from mps.collect import universe as uv
from mps.common.config import load_paths
from mps.common.logging import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=dt.date.fromisoformat, required=True, help="첫 달 (이 날짜 이후 첫 거래일부터)")
    ap.add_argument("--snapshot", type=dt.date.fromisoformat, help="일봉 스냅숏 날짜 (기본: 가장 최근)")
    args = ap.parse_args()
    paths = load_paths()
    log = setup_logging("build_universe", paths["logs"])

    snaps = storage.list_dates(paths["raw_daily"])
    if not snaps:
        sys.exit("일봉 스냅숏이 없습니다 (collect_daily.py 먼저)")
    snap = args.snapshot or snaps[-1]
    daily = storage.read_date(paths["raw_daily"], snap)
    listing_days = [d for d in (dt.date.fromisoformat(p.parent.name)
                                for p in paths["raw_listing"].glob("*/" + kmst.KOSPI_ZIP_NAME)) if d <= snap]
    if not listing_days:
        sys.exit("종목 마스터가 없습니다")
    master = kmst.load_kospi_master(kmst.master_path(paths["raw_listing"], max(listing_days)))
    preferred = set(master.loc[master["is_preferred"], "code"])

    settings = uv.load_universe_settings()
    days = uv.trading_days_from_daily(daily)
    months = uv.month_first_days(days, args.start, snap)
    u = uv.monthly_universe(daily, months, settings, preferred)
    union = uv.union_symbols(u, settings.extra_minute_symbols)
    out = paths["universe"] / snap.isoformat()
    out.mkdir(parents=True, exist_ok=True)
    u.to_csv(out / "monthly.csv", index=False)
    (out / "union.txt").write_text("\n".join(union) + "\n", encoding="utf-8")
    log.info("일봉 %d종목, 달 %d개 (%s~%s), 월별 %d종목, 합집합 %d종목 → %s", daily["symbol"].nunique(),
             len(months), months[0] if months else "-", months[-1] if months else "-", settings.top_n,
             len(union), out)


if __name__ == "__main__":
    main()
