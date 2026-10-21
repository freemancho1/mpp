#!/usr/bin/env bash
# KIS 수집 연결 실행: 일봉(오늘 스냅숏, 빠진 종목만) → 월별 종목군 → 분봉 백필 (이어 받기)
# 예: bash scripts/collect_chain.sh 2025-10-01
# 앞 단계가 실패하면(네트워크 끊김 등) 멈춘다. 같은 명령을 다시 실행하면 이어서 한다.
set -euo pipefail
START="${1:?첫 달 날짜 (예: 2025-10-01)}"
cd "$(dirname "$0")/.."
run() { conda run --no-capture-output -n ai_dev python "$@"; }
run scripts/collect_daily.py --kospi
run scripts/build_universe.py --start "$START"
ROOT="${MPP_DATA_ROOT:-$HOME/projects/datas/mpp}"
LATEST="$(ls -d "$ROOT"/universe/*/ | sort | tail -1)"
run scripts/collect_minute.py --symbols-file "${LATEST}union.txt"
