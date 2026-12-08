# 2026-12-08 OS 재설치 전 인수인계

> OS 를 Ubuntu 26.04 로 다시 설치하기 전에 남긴 진행 상황 기록
> 새 환경에서 Claude 가 "지금까지 진행 상황"을 물으면 이 문서를 먼저 읽고 답한다
> Claude 메모리(`~/.claude/...`)는 OS 와 함께 지워지므로 `claude-memory/` 에 사본을 두었다

---

#### 1. 멈춘 시점

- 2026-12-08 16:34 경, 사용자 요청으로 분봉 수집(`minute --keep-going`)을 Ctrl-C(SIGINT)로 멈췄다
  - 이번 실행 진행: 3050/86126 종목·일 (2025-12-12 처리 중), 저장 3013, 빈 결과 37, 오류 0
- 멈춘 시점의 `collect.py status`
  - 종목 마스터 2575종목 (KOSPI)
  - 수집 대상: universe 344 + context 1 (069500) = 345종목
  - 월별 종목군 11개월 (2026-02-02 ~ 2026-12-01)
  - 일봉 258,148행 (908종목, daily ok 908)
  - 분봉 11일치 (2025-11-28 ~ 2025-12-12), minute 기록 ok 3495 / empty 62
- 분봉은 같은 명령을 다시 실행하면 빠진 것부터 이어 받는다 (DB 의 수집 기록 기준)

#### 2. 지금까지 한 일 (mpp)

- 2026-11-25 저장소 리셋: 4개 모듈(collect → train → trade → stats) + SQLite CRUD 저장소 구조
  - 이전 코드는 태그 `archive/before-reset-2026-11-25` 에 남아 있다
  - 지금 있는 모듈은 수집(`src/mps/collect/`) 하나. train·trade·stats 는 빈 패키지
- 2026-12-08 mppx(손으로 다시 치던 저장소) 작업은 그만두고 mpp 에서만 진행하기로 했다
  - mpp `config/kis.yaml` 의 `calls_enabled` 는 사용자가 true 로 바꿨다 (현재 true, 커밋 안 된 변경)
- 2026-12-08 첫 실제 KIS 수집
  - `master` → `daily` → `universe` → `minute --keep-going` 순서로 실행
  - 시세는 실서버 조회 전용 클라이언트로 받는다 (`.env` QUOTE_SERVER=LIVE, 초당 8회). 주문은 모의만
  - 결정 기록: `docs/decisions/2026-12-08-live-quotes.md`
- 아직 하지 않은 것
  - 분봉 백필 마무리 (전체 약 9만 종목·일, 실서버 8회/초로 약 13시간)
  - 태그 `v0.1-collect` 은 제안만 했고 만들지 않았다
  - KOSDAQ 마스터 해석은 구현하지 않았다
  - 학습(train) 모듈은 사용자가 요청할 때 시작한다. 모의투자 주문은 데이터 수집·학습이 끝난 뒤

#### 3. 커밋되지 않은 변경 (사용자 작업, 폴더 백업에 포함됨)

- `config/kis.yaml` (calls_enabled true)
- `notebooks/collect/1_common.ipynb`, `2_store.ipynb`, `7_inspect_db.ipynb`, `8_quote_server_check.ipynb` (실행 결과·실습 수정)
- `src/mps/common/timeutil.py` (`_SECOND_PER_DAY` 상수 추가, 빈 줄 하나 추가)
- Claude 는 이 변경을 커밋하지 않았다. 새 환경에서 커밋할지 사용자에게 묻는다

#### 4. 백업해야 할 것 (모두 같은 디스크 `/` 에 있어 OS 설치로 지워진다)

- 코드: `/projects/mpp` (= `~/projects/mpp`, `~/projects` 는 `/projects` 를 가리키는 심볼릭 링크)
  - `.git` 포함 통째로. `.env` 도 이 안에 있다 (Claude 는 읽지 않음, 사용자가 직접 챙긴다)
- 데이터: `/projects/datas/mpp` (약 1.2GB)
  - 꼭 필요한 것: `db/mpp.sqlite3` (134MB, 마스터·일봉·종목군·분봉·수집 기록 전부)
  - 리셋 이전 자료: `raw/` 25MB, `synthetic/` 약 1GB, `universe/`, `logs/` — 지우지 않는 규칙이므로 함께 백업 권장
- `~/projects/mppx` 는 그만둔 저장소지만 필요하면 함께
- Claude 메모리는 `docs/handoff/claude-memory/` 에 복사해 두었다 (원래 위치 `~/.claude/projects/-projects-mpp/memory/`)
- conda 환경 `ai_dev` 패키지 목록: `docs/handoff/ai_dev-environment.yml` (Python 3.11.14)
- crontab 은 없었다

#### 5. 새 OS 에서 되살리는 순서

- Anaconda 설치 후 `conda env create -f docs/handoff/ai_dev-environment.yml`
  - 26.04 에서 일부 패키지 버전이 안 풀리면, 그 패키지만 버전을 풀고 다시 시도한다
- 코드는 `/projects/mpp` 에, 데이터는 `/projects/datas/mpp` 에 되돌린다 (`~/projects` → `/projects` 링크도 다시 만든다)
  - 경로가 바뀌면 `config/paths.yaml` 또는 `MPP_DATA_ROOT` 로 맞춘다
- `.env` 를 되돌린다
- Claude 메모리 복원 (선택): `docs/handoff/claude-memory/*.md` 를 새 환경의 `~/.claude/projects/-projects-mpp/memory/` 로 복사
  - 프로젝트 경로가 같으면 폴더 이름도 같다
- 확인: `conda run -n ai_dev pytest` → `python scripts/collect.py status` 가 1절 숫자와 같은지 본다
- 분봉 재개 (08:30~15:40 밖에서, 다른 KIS 호출 프로세스가 없을 때)
  - `setsid nohup conda run --no-capture-output -n ai_dev python scripts/collect.py minute --keep-going > /projects/datas/mpp/logs/collect_minute.out 2>&1 < /dev/null &`

#### 6. 주의

- KIS 분봉 과거 조회는 약 1년 전까지만 되고 그 경계가 매일 하루씩 당겨진다
  - OS 재설치로 쉬는 날 수만큼 가장 오래된 날짜(2025-11~12 초)의 분봉을 영영 못 받게 된다
- 재개 전 `daily` 와 `universe` 를 새로 돌릴지는 그때 판단한다 (일봉 끝 날짜가 2026-12-07 이다)
