#### 단계별 확인 노트북 (mppx 실습용)

- 2026-10-23 결정: mpp 의 수집을 멈추고, **데이터 수집부터 모든 단계를 mppx 에서 먼저 시험**한다. mppx 에서 끝까지 확인되면 같은 절차를 mpp 에서 실제로 돌린다
- 사용법: `~/projects/mpp` 의 코드를 보면서 `~/projects/mppx` 에 직접 타이핑하고, 같은 노트북을 mppx 에서 실행해 결과를 확인한다
  - 설정(`config/`)도 복사·링크하지 않고 직접 쓴다. 1·2 노트북의 설정 확인 셀(1-1, 2-0)이 mppx 설정을 mpp 설정과 비교한다
  - 수집도 mppx 에서 직접 돌린다. mppx 는 자기 데이터 루트(`~/projects/datas/mppx`)에 따로 쌓는다
- 단계
  - `1_data_collection.ipynb`: 1. 데이터 수집 (설정 확인 → 일봉 → 월별 종목군 → 분봉 → 실시간)
  - `2_model_training.ipynb`: 2. 모델 학습 (분봉 변환 → 피처 → 라벨 → 워크포워드 → 위약 검사)
  - `3_1_entry_points.ipynb`: 3-1. 진입점 도출 (셋업 후보 → 모델 예측 → 승인 → 리스크)
  - `3_2_exit_points.ipynb`: 3-2. 청산점 도출 (초기 손절·추적·본전·목표·장 마감 청산)
  - `3_3_trade_verification.ipynb`: 3-3. 거래 결과 검증 (주문 상태·모의 체결·엔진 리플레이 = 백테스트)
  - `4_trade_statistics.ipynb`: 4. 거래 내역 통계 (순손익·승률·손익비·낙폭·청산 사유)

##### mppx 처음 준비 (한 번만)

- 저장소와 폴더
  ```bash
  mkdir -p ~/projects/mppx && cd ~/projects/mppx && git init
  mkdir -p config src/mps scripts tests notebooks
  ```
- 그대로 복사하는 것 (타이핑할 내용이 아닌 것만)
  ```bash
  cp ~/projects/mpp/.gitignore ~/projects/mpp/pytest.ini .        # .gitignore 가 먼저 있어야 .env 가 커밋되지 않는다
  cp ~/projects/mpp/tests/__init__.py ~/projects/mpp/tests/conftest.py tests/
  cp -r ~/projects/mpp/tests/fixtures tests/                      # 저장된 KIS 응답
  cp ~/projects/mpp/scripts/_bootstrap.py scripts/
  cp -r ~/projects/mpp/notebooks/stages notebooks/
  ```
- KIS 키 파일 `.env`: 사용자가 직접 복사한다 (Claude 는 이 파일을 읽지 않는다)
  ```bash
  cp ~/projects/mpp/.env ~/projects/mppx/.env && chmod 600 ~/projects/mppx/.env
  git -C ~/projects/mppx check-ignore .env      # ".env" 가 출력되면 커밋 제외 확인
  ```
- 데이터 루트 폴더 (링크 없이 빈 폴더로 시작한다)
  ```bash
  mkdir -p ~/projects/datas/mppx
  ```

##### 설정 파일 (`config/`) 직접 쓰기

- mpp 의 `config/*.yaml` 을 보면서 mppx `config/` 에 같은 이름으로 친다. 주석도 같이 쳐서 값의 뜻을 읽는다
- **mpp 와 달라야 하는 값은 하나뿐**: `paths.yaml` 의 `data_root`
  ```yaml
  data_root: ~/projects/datas/mppx
  ```
- 단계별로 필요한 파일 (그 단계 코드를 치기 전에 먼저 친다)
  - 0 공통: `paths.yaml`, `trading_mode.yaml`(반드시 `mode: paper`), `market.yaml`, `costs.yaml`, `symbols.yaml`, `risk_limits.yaml`(장 마감 청산 시각을 달력이 쓴다)
  - 1 수집: `kis.yaml`, `universe.yaml`, `synthetic.yaml`
  - 2 학습: `strategy.yaml`, `model.yaml`
- 확인: 1-1(0 공통 + 1 수집 설정), 2-0(2 학습 설정) 셀이 mppx 설정을 읽어 mpp 설정과 키·값을 하나씩 비교한다. `data_root` 말고 다른 값이 다르면 오타다

##### mppx 에서 수집할 때 지킬 것

- **mpp 와 mppx 에서 동시에 KIS 를 부르지 않는다** (앱 키 하나, 호출 한도 초당 약 1회). mpp 수집은 2026-10-23 부터 멈춰 있다
  - 띄우기 전 확인: `pgrep -af "python scripts/collect_"` 가 비어 있어야 한다
- 접근 토큰 캐시(`kis.yaml` 의 `token.cache_dir`, `~/.cache/mpp/kis`)는 mpp 와 같은 값을 써도 된다. 같은 앱 키라 같은 토큰을 나눠 쓴다
- 분봉 백필은 전체를 받으면 수일이 걸린다 (344종목 × 약 260거래일, 호출 약 30만 회). mppx 에서는 `--max-tasks` 로 **작게 받아 동작만 확인**하고, 전체 백필은 mpp 에서 한다
- KIS 분봉 조회 범위는 매일 하루씩 줄어든다 (오래된 날부터 사라진다). mppx 시험이 길어질수록 mpp 에서 받을 수 있는 가장 오래된 날짜가 늦어진다. mpp 가 지금까지 받은 원본(`~/projects/datas/mpp/raw/`)은 그대로 남는다

##### 타이핑 순서

- 0 공통 (모든 단계가 쓴다): 위 0 공통 설정 파일 → `src/mps/__init__.py` 등 빈 `__init__.py` → `common/config.py` → `timeutil.py` → `calendar.py` → `ticks.py` → `costs.py` → `logging.py`
  - 테스트: `tests/test_config.py`, `test_time_calendar.py`, `test_ticks_costs.py`
- 각 노트북 첫 부분에 그 단계에서 칠 설정·파일·테스트 목록이 있다
- 파일 하나를 다 치면 그 파일 테스트를 바로 돌린다: `conda run -n ai_dev pytest -q tests/test_xxx.py`
- 노트북은 mppx 의 코드를 import 한다. 아직 치지 않은 모듈이 있으면 그 셀에서 ImportError 가 난다 → 그 단계 파일을 먼저 친다

##### 실행 환경

- 커널: VS Code 에서 `Python (ai_dev)` 를 고른다
- 첫 셀이 저장소 루트(`src/mps` 가 있는 폴더)를 찾아 `src/` 를 import 경로에 넣는다. mpp·mppx 어디서 열어도 그 저장소 코드와 설정을 쓴다
- 데이터 위치는 그 저장소 `config/paths.yaml` 의 `data_root` 를 따른다 (mpp: `~/projects/datas/mpp`, mppx: `~/projects/datas/mppx`)
- 테스트 전체: `conda run -n ai_dev pytest -m "not slow"` (빠름), `conda run -n ai_dev pytest` (엔진 리플레이 포함, 약 5분)

##### 2~4 단계가 읽는 가상 데이터와 학습 버전

- 실제 분봉은 아직 짧아 2단계 뒷부분과 3-1·3-2·3-3·4 노트북은 가상 데이터 `synthetic/swing-s7` 의 학습 버전 `intraday-v3` 와 그 백테스트 결과를 읽는다
- mppx 에서 직접 만든다 (같은 seed 면 mpp 와 바이트 단위로 같다)
  ```bash
  conda run -n ai_dev python scripts/gen_synthetic.py --variant swing-s7 --seed 7             # 1 단계까지 친 뒤
  conda run -n ai_dev python scripts/train.py --variant swing-s7 --version intraday-v3      # 2 단계까지 친 뒤, 약 2분
  conda run -n ai_dev python scripts/backtest.py --variant swing-s7 --version intraday-v3   # 3-3·4 단계까지 친 뒤, 수 초
  ```
- 같은 버전 이름으로 다시 만들면 덮어쓰지 않고 멈춘다. 코드를 바꿔 다시 학습하려면 새 이름(`intraday-v4` 등)을 쓰고 노트북의 `VERSION` 을 바꾼다

##### mppx 시험이 끝나면 (mpp 에서 실제 실행)

- mppx 에서 1~4 단계가 모두 확인되면 mpp 에서 같은 순서로 실제 수집을 다시 시작한다: `bash scripts/collect_chain.sh 2025-10-01` → 분봉 `--keep-going` → 거래일마다 실시간
- 모의투자 주문 시험(`paper_order_test.py`)은 데이터 수집과 모델 학습이 끝난 뒤에 한다 (2026-10-22 결정)
