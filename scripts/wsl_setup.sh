#!/usr/bin/env bash
# 집 PC(Windows 11 + WSL2 Ubuntu)에서 수집을 돌릴 환경을 만든다. 2026-12-10 결정
# 안내: docs/guides/wsl-home-backfill.md
#
# 하는 일 (여러 번 돌려도 된다. 이미 된 단계는 건너뛴다)
#   1. conda 가 없으면 Miniforge 를 ~/miniforge3 에 설치한다 (conda-forge 채널만 써 Anaconda 약관 확인이 필요 없다)
#   2. conda 환경 ai_dev 를 회사 PC 와 같은 Python·패키지 버전으로 만든다
#   3. 데이터 루트(config/paths.yaml data_root)를 만든다
#   4. .env 가 있는지 확인만 한다 (읽지 않는다. 없으면 만드는 방법을 보여 준다)
#   5. 테스트를 돌린다 (KIS 를 부르지 않는다)
# 수집은 돌리지 않는다. 안내문 4절의 명령으로 직접 시작한다
#
# 사용: 저장소 루트에서  bash scripts/wsl_setup.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="ai_dev"
MINIFORGE_DIR="$HOME/miniforge3"
MINIFORGE_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
# 회사 PC ai_dev 와 같은 버전 (2026-12-10 기준). 버전이 다르면 테스트 결과나 피처 계산이 달라질 수 있어 고정한다
PYTHON_VERSION="3.11"
PACKAGES=(
  "httpx==0.28.1"
  "pandas==2.3.3"
  "numpy==2.3.5"
  "scikit-learn==1.8.0"
  "pyyaml==6.0.3"
  "joblib==1.5.3"
  "tzdata==2025.3"
  "pytest==9.1.1"
)

step() { printf '\n==== %s\n' "$*"; }

step "0. 환경 확인"
if ! grep -qi microsoft /proc/version 2>/dev/null; then
  echo "주의: WSL 이 아닌 것 같습니다. 회사 PC 에서는 돌리지 마세요 (이미 환경이 있습니다)"
  read -r -p "그래도 계속할까요? [y/N] " answer
  [[ "$answer" == "y" ]] || exit 1
fi
case "$REPO_ROOT" in
  /mnt/*)
    # Windows 드라이브(/mnt/c) 위의 SQLite 는 느리고 파일 잠금이 믿을 수 없다
    echo "저장소가 Windows 드라이브($REPO_ROOT)에 있습니다. WSL 홈(~/projects/mpp)으로 옮긴 뒤 다시 돌리세요"
    exit 1 ;;
esac
for tool in curl git; do
  command -v "$tool" >/dev/null || { echo "$tool 이 없습니다: sudo apt update && sudo apt install -y $tool"; exit 1; }
done

step "1. conda"
if command -v conda >/dev/null; then
  echo "conda 있음: $(command -v conda)"
elif [[ -x "$MINIFORGE_DIR/bin/conda" ]]; then
  echo "Miniforge 있음: $MINIFORGE_DIR"
else
  installer="$(mktemp --suffix=.sh)"
  curl -fsSL "$MINIFORGE_URL" -o "$installer"
  bash "$installer" -b -p "$MINIFORGE_DIR"
  rm -f "$installer"
  "$MINIFORGE_DIR/bin/conda" init bash >/dev/null
  echo "Miniforge 설치: $MINIFORGE_DIR (새 터미널부터 conda 명령을 바로 쓸 수 있습니다)"
fi
CONDA="$(command -v conda || echo "$MINIFORGE_DIR/bin/conda")"

step "2. conda 환경 $ENV_NAME"
if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "환경 있음: $ENV_NAME"
else
  "$CONDA" create -y -n "$ENV_NAME" -c conda-forge --override-channels "python=$PYTHON_VERSION"
fi
"$CONDA" run -n "$ENV_NAME" python -m pip install --quiet "${PACKAGES[@]}"
"$CONDA" run -n "$ENV_NAME" python -c "import httpx, pandas, sklearn, yaml; print('패키지 확인 완료')"

step "3. 데이터 루트"
data_root="$("$CONDA" run -n "$ENV_NAME" python -c "
import sys; sys.path.insert(0, '$REPO_ROOT/src')
from mps.common.config import load_paths; print(load_paths().data_root)")"
mkdir -p "$data_root/db" "$data_root/logs"
echo "데이터 루트: $data_root"

step "4. .env"
if [[ -f "$REPO_ROOT/.env" ]]; then
  echo ".env 있음 (내용은 읽지 않습니다)"
else
  cat <<'EOF'
.env 가 없습니다. 회사 PC 의 .env 와 같은 내용으로 직접 만드세요
(키를 메신저·메일·클라우드 드라이브로 보내지 말고, 보면서 직접 입력하는 것을 권합니다)
  nano ~/projects/mpp/.env
코드가 읽는 이름 (회사 PC .env 에 있는 것만 같은 값으로)
  TRADING_MODE, QUOTE_SERVER
  KIS_APP_KEY, KIS_APP_SECRET, KIS_ACCOUNT_NO, KIS_ACCOUNT_PRODUCT_CODE
  KIS_QUOTE_APP_KEY, KIS_QUOTE_APP_SECRET      (QUOTE_SERVER=LIVE 일 때)
저장 뒤: chmod 600 ~/projects/mpp/.env
EOF
fi

step "5. 테스트 (KIS 를 부르지 않는다)"
cd "$REPO_ROOT"
"$CONDA" run -n "$ENV_NAME" pytest -q 2>&1 | tail -3

step "끝"
echo "다음: docs/guides/wsl-home-backfill.md 의 '4. 주말 백필' 순서대로 진행하세요"
