"""KIS 수집 진행 상황 (로컬 파일만 읽는다. KIS 를 부르지 않는다).

예: conda run -n ai_dev python scripts/collect_status.py

- 일봉: 가장 최근 스냅숏의 종목 수
- 종목군: 가장 최근 universe/ 의 합집합 종목 수
- 분봉: 날짜별 저장 종목 수, 합집합 기준 완료 날짜 수, 빈 결과 수, 가장 오래된·최근 날짜
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from mps.collect import kis_minute
from mps.collect import storage
from mps.common.config import load_paths


def main() -> None:
    paths = load_paths()
    snaps = storage.list_dates(paths["raw_daily"])
    if snaps:
        print(f"일봉: 스냅숏 {snaps[-1]} 종목 {len(storage.date_symbols(paths['raw_daily'], snaps[-1]))}개 "
              f"(스냅숏 {len(snaps)}개)")
    else:
        print("일봉: 없음")

    unions = sorted(paths["universe"].glob("*/union.txt")) if paths["universe"].is_dir() else []
    target: list[str] = []
    if unions:
        # 가장 최근 종목군의 합집합 = 분봉 수집 대상
        target = [line.strip() for line in unions[-1].read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"종목군: {unions[-1].parent.name} 합집합 {len(target)}종목 (첫 5개 {target[:5]})")
    else:
        print("종목군: 없음 (build_universe.py 전)")

    base = paths["raw_minute"]
    days = storage.list_dates(base)
    empty = kis_minute.EmptyResultLog(base).load()
    if not days:
        print(f"분봉: 없음 (빈 결과 기록 {len(empty)}건)")
        return
    # 날짜별 저장된 종목 집합
    symbols_by_day = {day: storage.date_symbols(base, day) for day in days}
    wanted = set(target)
    # 완료된 날 = 대상 종목이 모두 "저장됨" 또는 "빈 결과로 기록됨" 인 날
    empty_by_day: dict = {}
    for symbol, empty_day in empty:
        empty_by_day.setdefault(empty_day, set()).add(symbol)
    complete = [day for day in days
                if wanted and wanted <= symbols_by_day[day] | empty_by_day.get(day, set())]
    print(f"분봉: 날짜 {len(days)}일 ({days[0]} ~ {days[-1]}), 빈 결과 기록 {len(empty)}건")
    if wanted:
        print(f"  합집합 기준 완료 {len(complete)}일, 진행 중 {len(days) - len(complete)}일")
    # 최근 3일의 진행 상황
    for day in days[-3:]:
        print(f"  {day}: {len(symbols_by_day[day])}종목")


if __name__ == "__main__":
    main()
