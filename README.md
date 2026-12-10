# MPP (Muse Pulse Project)

> 한국 주식 데이트레이딩 자동매매 시스템 MPS(Muse Pulse System)의 설계·개발 기준 문서
> 결정이 바뀌면 이 문서를 먼저 고친다
> 최종 수정: 2026-11-25 (저장소 리셋, 4개 모듈 구조로 재시작)

---

#### 1. 프로젝트 개요

- 목적: KOSPI 종목의 장중 매매 타이밍을 포착하고 주문까지 자동화한다
- 매매 스타일: 데이트레이딩. 장중에 진입하고 매매 조건으로 청산한다. 장 마감(15:15)에 남은 보유를 모두 청산한다 (오버나이트 없음)
- 학습과 매매 대상을 나눈다
  - 모델 학습: 거래대금 상위 약 200종목(학습 종목군)의 분봉
  - 실제 매매: `config/symbols.yaml` 의 N개(N<10) 종목. 1단계는 삼성전자(005930)
- 브로커: 한국투자증권 KIS Open API. 개발 중에는 **모의투자 서버와 모의투자 키만** 쓴다
- 목표 함수는 적중률이 아니라 거래비용 차감 후 위험 대비 수익이다
  - 매도 거래세 0.20%, 왕복 비용은 대략 0.25~0.35%. 하루 0~3회의 선별된 거래를 기본으로 한다

---

#### 2. 4개 모듈

- 시스템을 4개 모듈로 나눠 **하나씩 차례로** 만든다. 앞 모듈이 끝나고 검증된 뒤 다음 모듈로 간다
- 모듈끼리는 함수를 직접 부르지 않고 **저장소(DB)를 거쳐** 데이터를 주고받는다

##### 2.1 수집 (`src/mps/collect/`) — 진행 중

- KIS 모의투자 키로 모델 학습용 과거 데이터를 모은다
- 흐름: 종목 마스터 → 일봉 → 월별 학습 종목군(거래대금 상위 200) → 분봉 백필
- 수집 대상은 출처별로 관리한다: 월별 종목군(`universe`), 시장 맥락(`context`, 예: 069500 KODEX 200), 직접 추가(`manual`)
  - `catalog` 명령으로 마스터의 종목 종류(주권·ETF·ETN·리츠 등)를 살펴보고, `probe` 로 KIS 데이터가 나오는지 확인한 뒤 대상에 넣는다
- KIS 분봉 조회는 약 1년 전까지만 된다 (2026-10-21 실측). 매일 가장 오래된 날이 사라지므로 오래된 날부터 받는다

##### 2.2 학습 (`src/mps/train/`) — 진행 중

- 수집한 분봉으로 피처·라벨을 만들고 진입 모델을 학습한다
- 원칙: 미래 정보 차단, 시간 순서 분할(purge/embargo), 비용 차감 후 승패 라벨, 단순한 모델(HGB)부터
- 매수: 후보 칸 → 모델 판단(기대 순수익률). 후보 방식 A(규칙 신호)·B(5분 간격)·C(B + 신호 피처)를 같은 틀에서 비교해 고른다
- 매도: 청산 규칙 ①초기 손절 ②추적 손절 ③본전 ④조임 ⑤15:15 강제 청산 (`config/strategy.yaml`, `common/exits.py`)
- 흐름: `scripts/train.py dataset` → `run --mode A|B|C` → `compare` → `holdout --run <id>` (한 번만)
- 결정 기록: `docs/decisions/2026-12-09-train-candidates.md`

##### 2.3 거래 (`src/mps/trade/`) — 예정

- 학습된 모델로 장중에 진입·청산을 판단하고 KIS 모의투자로 주문한다
- 리스크 한도(일일 손실, 거래 횟수, 연속 손실), 긴급 정지, 15:15 전량 청산을 둔다
- 2026-10-22 결정: 데이터 수집과 모델 학습이 끝날 때까지 모의투자 주문은 하지 않는다

##### 2.4 통계 (`src/mps/stats/`) — 예정

- 거래 기록으로 손익·승률·낙폭 등 성과를 계산하고 보관한다

---

#### 3. 저장소 (CRUD)

- 모든 데이터는 SQLite 파일 하나(`<데이터 루트>/db/mpp.sqlite3`)에 둔다
- 4개 모듈은 SQL을 직접 쓰지 않는다. `src/mps/store/` 의 저장소 클래스만 부른다
  - 저장소마다 create(추가)·read(조회)·update(수정)·delete(삭제)와 upsert(있으면 교체, 없으면 추가)를 같은 모양으로 둔다
- 테이블은 모듈별 마이그레이션으로 늘린다. 스키마 버전은 `PRAGMA user_version` 으로 관리한다
  - 수집: `instruments`, `collect_targets`, `universe_members`, `daily_bars`, `minute_bars`, `collect_log`
  - 학습·거래·통계: 각 모듈을 만들 때 추가한다
- 시각은 KST 시간대가 있는 값으로 다룬다. DB에는 epoch ns 정수로 두고, 변환은 `store/base.py` 한곳에서만 한다
- 수집 원본(마스터·일봉·분봉)은 키 기준 upsert만 한다. 삭제는 사람이 명시적으로 부를 때만 쓴다
- 원본에서 다시 만들 수 있는 계산 결과(월별 종목군)는 달 단위로 교체한다

---

#### 4. 경로와 구성

##### 4.1 경로

- 프로젝트 루트: `~/projects/mpp` (Git 저장소)
- 데이터 루트: `~/projects/datas/mpp` (저장소 밖). `config/paths.yaml` 또는 환경변수 `MPP_DATA_ROOT`
  - `db/mpp.sqlite3`: 저장소 DB
  - `logs/`: 실행 로그
  - 리셋 전에 만든 `raw/`, `synthetic/` 등은 그대로 남아 있다. 새 코드는 쓰지 않는다

##### 4.2 저장소 구성

- `config/`: 경로, KIS 접속·수집 설정, 학습 종목군 규칙, 시장 운영 정보, 매매 종목 (실전/모의 전환은 `.env` 의 `TRADING_MODE`, 시세 수집 서버는 `.env` 의 `QUOTE_SERVER`)
- `src/mps/`
  - `common/`: 4개 모듈 공통 (설정, KST 시간, 거래 캘린더, 로깅, 거래비용·호가단위, 청산 규칙)
  - `store/`: CRUD 저장소 계층
  - `kis/`: KIS API 접근 (REST 클라이언트, 종목 마스터). 수집과 거래가 함께 쓴다
  - `collect/`, `train/`, `trade/`, `stats/`: 4개 모듈
- `scripts/`: 실행 진입점 (`collect.py`, `train.py`)
- `notebooks/`: mppx 실습용 단계별 노트북 (모듈별 폴더, 예: `notebooks/collect/`). 운영 코드와 분리한다
- `tests/`: 모듈별 테스트, `fixtures/kis/` 저장된 KIS 응답
- `docs/decisions/`: 결정 기록
- `docs/guides/`: 사람이 따라 하는 작업 안내 (예: 집 PC WSL 백필 `wsl-home-backfill.md`)

##### 4.3 mpp 와 mppx

- `~/projects/mpp`: Claude가 만든 코드
- `~/projects/mppx`: 개발자가 mpp 코드를 보며 직접 쓰고 시험하는 코드 (데이터 루트 `~/projects/datas/mppx`)
- 같은 APP KEY 를 쓰므로 mpp 와 mppx 에서 KIS 를 동시에 부르지 않는다
  - `config/kis.yaml` 의 `calls_enabled` 가 true 인 저장소만 KIS 를 부를 수 있다. 2026-11-25 부터 mppx 시험이 끝날 때까지 mppx 만 true
- 실습 노트북: `notebooks/collect/` (mpp 코드를 mppx 에 치면서 단계별로 확인한다. 안내는 그 폴더 README)

---

#### 5. 개발 단계

- 1단계 수집: 모듈 1 완성 → 학습 종목군 1년치 분봉 백필 → 매일 장 마감 후 이어 받기 (`collect.py routine`, cron. 1년 넘게 누적, `docs/decisions/2026-12-09-daily-routine.md`)
- 2단계 학습: 피처·라벨·워크포워드 검증, HGB 기준선 → 시계열 모델
- 3단계 거래: 실시간 판단·주문·리스크, 모의투자 운영 (최소 4~8주)
- 4단계 통계: 성과 집계·보고
- 그 뒤: 소액 실전 → 증액, N종목 확장
- 동작하는 지점마다 태그를 붙인다 (예: `v0.1-collect`)

---

#### 6. 안전

- API 키·토큰은 `.env` 에 두고 Git 에서 제외한다
- 개발·테스트는 모의투자만 쓴다. 실전 전환은 `.env` 의 `TRADING_MODE=LIVE` 를 사람이 직접 써야만 된다 (없으면 PAPER)
- 예외: 시세 수집은 `.env` 의 `QUOTE_SERVER=LIVE` 이면 실전 키로 실서버의 시세 조회만 한다. 주문·계좌 요청은 코드에서 막는다 (`docs/decisions/2026-12-08-live-quotes.md`)
- 리스크 한도·긴급 정지 코드는 사람이 검토하고 테스트로 확인한다
- 특정 매매에 대한 투자 권유가 아니라 시스템 설계·검증 관점에서 다룬다

---

#### 7. 변경 이력

- 2026-10-14 ~ 10-23: 첫 설계와 구현 (합성 데이터 파이프라인, KIS 수집, 엔진·브로커). 태그 `archive/before-reset-2026-11-25` 에 보관
- 2026-11-25: 저장소 리셋. 4개 모듈(수집·학습·거래·통계)과 SQLite CRUD 저장소 구조로 재시작. 결정 기록: `docs/decisions/2026-11-25-reset.md`
- 2026-12-08: 시세 수집 서버를 `QUOTE_SERVER` 로 따로 정하고, 실서버는 조회 전용으로만 연다. 결정 기록: `docs/decisions/2026-12-08-live-quotes.md`
- 2026-12-09: 매일 이어 받기(`collect.py routine`, cron), 학습 모듈(후보 방식 A·B·C 비교). 결정 기록: `docs/decisions/2026-12-09-daily-routine.md`, `docs/decisions/2026-12-09-train-candidates.md`
- 2026-12-10: 과거 분봉 백필을 집 PC(WSL)에서 하고 회사 PC DB 로 합친다 (`collect.py export`, `merge`, `minute --stop-on-blackout`). 결정 기록: `docs/decisions/2026-12-10-home-backfill-merge.md`
- 2026-12-10: 지수 일봉·종목별 투자자 매매동향 수집 추가, 지수 분봉은 KODEX 코스닥150(229200) 분봉으로 대신 (`collect.py index`, `investor`). 결정 기록: `docs/decisions/2026-12-10-more-datasets.md`
