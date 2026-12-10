#### 수집 모듈 실습 노트북 (mppx 용)

- mpp(Claude가 만든 코드)를 보면서 `~/projects/mppx` 에 직접 치고, 이 노트북을 mppx 에서 실행해 단계마다 확인한다
- 2026-12-08 결정: mppx 작업을 그만두고 **APP KEY 는 mpp 가 쓴다** (mpp `config/kis.yaml calls_enabled: true`)
  - 2026-11-25 ~ 12-07 에는 mppx 가 키를 썼다. mppx 에서 계속 연습한다면 mppx 쪽은 `calls_enabled: false` 로 두고 KIS 를 부르는 셀은 건너뛴다
- 2026-12-08 결정: 서버를 용도별로 나눈다 (`docs/decisions/2026-12-08-live-quotes.md`)
  - **수집(시세 조회)**: `.env` 의 `QUOTE_SERVER` (PAPER|LIVE, 없으면 PAPER). LIVE 면 실전 키(`KIS_QUOTE_APP_KEY`)로 실서버의 시세 TR 만 부른다
    - 노트북의 KIS 셀은 모두 조회 전용 클라이언트(`quote_client`, 허용 목록 TR 만)를 쓴다
  - **거래·통계(주문·계좌)**: `.env` 의 `TRADING_MODE` → 늘 모의(PAPER)
- 노트북의 KIS 셀은 `scripts/collect.py` 와 같은 잠금(`<로그 폴더>/collect.lock`)을 잡는다. cron `routine` 이나 다른 수집이 돌고 있으면 "건너뜀"을 찍는다
- 노트북은 열린 저장소의 코드·설정·데이터 루트를 쓴다. 첫 셀이 `src/mps` 가 있는 폴더를 찾아 import 경로에 넣는다
  - mppx 에서 열면 mppx 코드와 `~/projects/datas/mppx`
  - 아직 치지 않은 파일이 있으면 그 셀에서 ImportError 가 난다 → 그 단계 파일을 먼저 친다

##### 단계

- `1_common.ipynb`: 공통 바탕 (설정 비교, 경로·모드, KST 시각, 캘린더, 로깅). KIS 호출 없음
- `2_store.ipynb`: 저장소 CRUD (마이그레이션, CRUD 한 바퀴, upsert, 트랜잭션, 시간대 검사, 수집 대상 출처). KIS 호출 없음
- `3_kis_master.ipynb`: KIS 접속 (키, 호출 간격, 재시도)과 종목 마스터 → DB. 토큰 1번 + 마스터 다운로드
- `4_daily_universe.ipynb`: 시세 응답 해석, 상위 30종목 일봉, 월별 종목군(미래 정보 차단 확인). KIS 약 100번 (2~3분)
- `5_minute.ipynb`: 분봉 6건 백필, 이어 받기, 지우고 다시 받기. KIS 약 25번 (장중에는 멈춘다)
- `6_catalog_cli.ipynb`: 마스터 탐색, probe, 수집 대상 추가·끄기, `scripts/collect.py`, 전체 테스트. KIS 약 15번
- `7_inspect_db.ipynb`: 저장된 데이터 점검 (테이블별 행 수, 일봉 진행률·남은 시간, 종목별 기간, 값 이상, 종목군·수집 대상·분봉, 최근 오류). DB 만 읽음, KIS 호출 없음, 수집 중에도 실행 가능
- `8_quote_server_check.ipynb`: 시세 서버 확인 (2026-12-08 결정). 같은 종목·날짜를 모의와 실서버에서 받아 값 비교, 조회 전용 잠금 확인, 실서버 호출 한도 측정. KIS 모의 약 15번 + 실서버 약 135번. 다른 collect.py 가 돌지 않을 때 실행
- `9_more_datasets.ipynb`: 지수 일봉·종목별 투자자 매매동향 (2026-12-10), 마이그레이션 3단계, 미래 정보 주의(D-1일 값만), DB 주고받기(`export`·`merge`) 연습. KIS 약 30번 (지수 1개, 투자자 2종목)

##### mppx 처음 준비 (한 번만)

- mppx 에는 2026-10 에 친 옛 구조 파일(`config/costs.yaml` 등, `src/mps/common/config.py`)이 있다. 새 구조로 다시 치므로 옮겨 둔다
  ```bash
  cd ~/projects/mppx
  mkdir -p _old_2026-10 && mv config src notebooks _old_2026-10/
  mkdir -p config src/mps scripts tests notebooks
  ```
- `.gitignore` 에 `_old_2026-10/` 를 더하거나, 필요 없으면 나중에 지운다
- 그대로 복사하는 것 (타이핑할 내용이 아닌 것만)
  ```bash
  cp ~/projects/mpp/pytest.ini .
  cp ~/projects/mpp/tests/__init__.py ~/projects/mpp/tests/conftest.py ~/projects/mpp/tests/kis_fake.py tests/
  cp -r ~/projects/mpp/tests/fixtures tests/                 # 저장된 KIS 응답
  cp -r ~/projects/mpp/notebooks/collect notebooks/
  ```
- `.env` 는 2026-10-23 에 복사해 둔 것이 mppx 에 있다. 커밋 제외 확인: `git -C ~/projects/mppx check-ignore .env` 가 `.env` 를 출력해야 한다
- 데이터 루트: `mkdir -p ~/projects/datas/mppx` (비어 있는 것이 정상)

##### 타이핑 순서 (각 노트북 첫머리에도 있다)

- 1: config 5개 (`paths.yaml` `market.yaml` `symbols.yaml` `kis.yaml` `universe.yaml`) + `.env` 의 `TRADING_MODE=PAPER` → `src/mps/__init__.py` → `common/` (`__init__` `timeutil` `config` `calendar` `log`)
  - mpp 와 달라야 하는 값: `paths.yaml data_root: ~/projects/datas/mppx`, `kis.yaml calls_enabled: true`
- 2: `store/` (`migrations` `db` `base` `instruments` `targets` `universe` `daily_bars` `minute_bars` `collect_log` `__init__`)
- 3: `kis/` (`__init__` `rest` `master`) → `collect/` (`__init__` `runtime` `master`)
- 4: `collect/quotes` → `collect/daily` → `collect/universe`
- 5: `collect/minute`
- 6: `collect/catalog` → `scripts/collect.py`
- 9: `store/migrations` 3단계 → `store/index_daily_bars` → `store/investor_daily` → `store/base`·`db`·`merge` (합치기) → `collect/quotes` 추가분 → `collect/keyed` → `collect/index` → `collect/investor` → `scripts/collect.py` 추가분
- 테스트 파일(`tests/test_*.py`)은 쳐도 되고 복사해도 된다. `test_store.py`, `test_collect_steps.py` 는 읽어 보며 치기를 권한다
- 파일 하나를 다 치면 노트북 마지막 셀이나 터미널로 테스트를 돌린다: `conda run -n ai_dev pytest -q tests/test_xxx.py`

##### KIS 를 부르는 셀에서 지킬 것

- 같은 APP KEY 로 다른 프로세스가 KIS 를 부르는 중이면 실행하지 않는다 (셀이 잠금으로 건너뛴다). 확인: `pgrep -af "scripts/collect.py"`
  - 호출 한도: 모의 서버 초당 약 1회, 실서버 초당 약 10회 (설정 0.9 / 8.0)
- 노트북은 **작게** 받는다 (일봉 30종목, 분봉 6건). 전체 백필은 연습이 끝난 뒤 터미널 명령으로 한다
  - 전체 일봉 약 50분, 분봉은 종목군 합집합 × 약 280거래일이라 며칠이 걸린다
- 분봉 백필은 거래일 08:30~15:40 에 스스로 멈춘다. 노트북 5 는 15:40 이후나 주말에 실행한다

##### 실행 환경

- 커널: VS Code 에서 `Python (ai_dev)` 를 고른다
- 그림의 한글 글꼴: 나눔고딕 (없으면 기본 글꼴)

##### 지금 운영 (2026-12-10 기준)

- 매일 이어 받기는 mpp 에서 cron `collect.py routine` 이 돈다 (평일 15:45, 재부팅 뒤). 순서: master → daily → index → universe → investor → minute
- 과거 분봉 백필은 주말에 집 PC(WSL)에서 돌리고 월요일에 `merge` 로 합친다 (`docs/guides/wsl-home-backfill.md`)
