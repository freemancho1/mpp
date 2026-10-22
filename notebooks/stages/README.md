#### 단계별 확인 노트북 (mppx 실습용)

- 목적: 지금까지 만든 MPS 코드를 단계 순서대로 열어 보고, 핵심 계산을 직접 손으로 해 본 뒤 프로젝트 함수 결과와 `assert` 로 대조한다
- 사용법: `~/projects/mpp` 의 코드를 보면서 `~/projects/mppx` 에 직접 타이핑하고, 같은 노트북을 mppx 에서 실행해 결과가 같은지 본다
- 단계
  - `1_data_collection.ipynb`: 1. 데이터 수집 (KIS 분봉·일봉·실시간, 추가 전용 저장소, 종목군)
  - `2_model_training.ipynb`: 2. 모델 학습 (분봉 변환 → 피처 → 라벨 → 워크포워드 → 위약 검사)
  - `3_1_entry_points.ipynb`: 3-1. 진입점 도출 (셋업 후보 → 모델 예측 → 승인 → 리스크)
  - `3_2_exit_points.ipynb`: 3-2. 청산점 도출 (초기 손절·추적·본전·목표·장 마감 청산)
  - `3_3_trade_verification.ipynb`: 3-3. 거래 결과 검증 (주문 상태·모의 체결·엔진 리플레이 = 백테스트)
  - `4_trade_statistics.ipynb`: 4. 거래 내역 통계 (순손익·승률·손익비·낙폭·청산 사유)

##### mppx 처음 준비 (한 번만)

- 저장소 만들기
  ```bash
  mkdir -p ~/projects/mppx && cd ~/projects/mppx && git init
  # 타이핑하지 않고 그대로 복사하는 것: 설정, 테스트 설정, 테스트 공용 파일, 저장된 KIS 응답, 스크립트 부트스트랩
  cp -r ~/projects/mpp/config ~/projects/mpp/pytest.ini ~/projects/mpp/.gitignore .
  mkdir -p src/mps scripts tests notebooks
  cp ~/projects/mpp/tests/__init__.py ~/projects/mpp/tests/conftest.py tests/
  cp -r ~/projects/mpp/tests/fixtures tests/
  cp ~/projects/mpp/scripts/_bootstrap.py scripts/
  cp -r ~/projects/mpp/notebooks/stages notebooks/
  ```
- 데이터 루트를 mpp 와 나눈다: `config/paths.yaml` 의 한 줄만 바꾼다
  ```yaml
  data_root: ~/projects/datas/mppx
  ```
- 수집 원본은 mpp 것을 읽기만 한다 (심볼릭 링크). 학습·백테스트 결과는 mppx 폴더에 따로 쌓인다
  ```bash
  mkdir -p ~/projects/datas/mppx
  ln -s ~/projects/datas/mpp/raw ~/projects/datas/mppx/raw
  ln -s ~/projects/datas/mpp/universe ~/projects/datas/mppx/universe
  ```
- **mppx 에서는 KIS 를 부르는 스크립트를 돌리지 않는다** (`collect_daily.py`, `collect_minute.py`, `collect_realtime.py`, `paper_order_test.py`)
  - 앱 키가 하나라 mpp 의 백필·실시간 수집과 호출 한도를 나눠 쓰게 된다
  - mppx 의 `raw/` 는 mpp 를 가리키는 링크라, 수집 스크립트를 돌리면 mpp 원본에 쓰게 된다
  - 그래서 `.env` 는 mppx 에 복사하지 않는다. 1단계 확인은 저장된 파일·테스트·`collect_status.py` 로 한다
- 가상 데이터는 mppx 에서 직접 만든다 (같은 seed 면 mpp 와 바이트 단위로 같다)
  ```bash
  conda run -n ai_dev python scripts/gen_synthetic.py --variant swing-s7 --seed 7
  ```

##### 타이핑 순서

- 0 공통 (모든 단계가 쓴다): `src/mps/__init__.py` 등 빈 `__init__.py` → `common/config.py` → `timeutil.py` → `calendar.py` → `ticks.py` → `costs.py` → `logging.py`
  - 테스트: `tests/test_config.py`, `test_time_calendar.py`, `test_ticks_costs.py`
- 각 노트북 첫 부분에 그 단계에서 타이핑할 파일과 테스트 목록이 있다
- 파일 하나를 다 치면 그 파일 테스트를 바로 돌린다: `conda run -n ai_dev pytest -q tests/test_xxx.py`
- 노트북은 mppx 의 코드를 import 한다. 아직 치지 않은 모듈이 있으면 그 셀에서 ImportError 가 난다 → 그 단계 파일을 먼저 친다

##### 실행 환경

- 커널: VS Code 에서 `Python (ai_dev)` 를 고른다
- 첫 셀이 저장소 루트(`src/mps` 가 있는 폴더)를 찾아 `src/` 를 import 경로에 넣는다. mpp·mppx 어디서 열어도 그 저장소 코드를 쓴다
- 데이터 위치는 `config/paths.yaml` 의 `data_root` 를 따른다 (mpp: `~/projects/datas/mpp`, mppx: `~/projects/datas/mppx`)
- 테스트 전체: `conda run -n ai_dev pytest -m "not slow"` (빠름), `conda run -n ai_dev pytest` (엔진 리플레이 포함, 약 5분)

##### 3~4 단계가 읽는 가상 데이터 학습 버전

- 3-1·3-2·3-3·4 노트북은 `synthetic/swing-s7` 의 학습 버전 `intraday-v3` 와 그 백테스트 결과를 읽는다
- mppx 에서 처음 한 번 만든다 (2 단계까지 타이핑한 뒤 학습, 3-3·4 단계까지 타이핑한 뒤 백테스트)
  ```bash
  conda run -n ai_dev python scripts/train.py --variant swing-s7 --version intraday-v3      # 약 2분
  conda run -n ai_dev python scripts/backtest.py --variant swing-s7 --version intraday-v3   # 수 초
  ```
- 같은 버전 이름으로 다시 만들면 덮어쓰지 않고 멈춘다. 코드를 바꿔 다시 학습하려면 새 이름(`intraday-v4` 등)을 쓰고 노트북의 `VERSION` 을 바꾼다
