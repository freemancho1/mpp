"""DB 스키마 마이그레이션 목록.

규칙 (CLAUDE.md 5절)
- 단계는 버전 1부터 1씩 늘린다. 이미 커밋한 단계는 고치지 않고, 바꿀 것이 있으면 새 단계를 덧붙인다
  (이미 만들어진 DB 파일은 user_version 보다 큰 단계만 적용하므로, 지난 단계를 고치면 그 DB 에는 반영되지 않는다)
- module 에 어느 모듈(collect/train/trade/stats)의 테이블인지 적는다

저장값 규칙 (변환은 store/base.py)
- 시각: INTEGER epoch 나노초 (KST aware datetime 에서 변환). 컬럼 이름 *_at 또는 ts
- 날짜: TEXT 'YYYY-MM-DD' (KST 기준 날짜)
- 참거짓: INTEGER 0/1
- 가격: INTEGER 원, 거래량: INTEGER 주, 거래대금: INTEGER 원
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Migration:
    """스키마 한 단계. version: 1부터 연속, module: 테이블 주인 모듈, sql: 세미콜론으로 끝나는 문장들."""

    version: int
    module: str
    description: str
    sql: str


# ----- 1: 수집 모듈 테이블 -----

_COLLECT_V1 = """
-- 종목 마스터 (KIS 마스터 파일을 받을 때마다 upsert). 마스터에서 사라진 종목도 지우지 않는다 (상장폐지 종목 학습용)
CREATE TABLE instruments (
    symbol        TEXT PRIMARY KEY,          -- 단축코드 6자리 (예: 005930, 0088K0 처럼 영문이 섞일 수 있다)
    name          TEXT NOT NULL,             -- 한글 종목명
    market        TEXT NOT NULL,             -- KOSPI (KOSDAQ 은 나중에)
    group_code    TEXT NOT NULL,             -- 증권 그룹: ST 주권, EF ETF, EN ETN, RT 리츠 등
    is_preferred  INTEGER NOT NULL DEFAULT 0,
    is_kospi200   INTEGER NOT NULL DEFAULT 0,
    is_spac       INTEGER NOT NULL DEFAULT 0,
    is_managed    INTEGER NOT NULL DEFAULT 0,  -- 관리종목
    is_halted     INTEGER NOT NULL DEFAULT 0,  -- 거래정지
    listed_date   TEXT,                      -- 상장일 (마스터에 없으면 NULL)
    base_price    INTEGER,                   -- 기준가 (원, 마스터 받은 날 기준)
    market_cap    INTEGER,                   -- 시가총액 (억원, 마스터 값 그대로)
    extra_json    TEXT,                      -- 위에 없는 마스터 필드 전부 (JSON). 나중에 필요한 필드를 꺼내 쓴다
    master_date   TEXT NOT NULL,             -- 이 행을 갱신한 마스터 파일 받은 날
    updated_at    INTEGER NOT NULL
);
CREATE INDEX instruments_group ON instruments (group_code);

-- 수집 대상. 같은 종목이 여러 출처로 들어 있을 수 있다 (예: 069500 이 context 와 manual 둘 다)
-- 분봉 백필은 enabled = 1 인 행의 종목 합집합을 받는다
CREATE TABLE collect_targets (
    symbol      TEXT NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('universe', 'context', 'manual')),
    enabled     INTEGER NOT NULL DEFAULT 1,
    note        TEXT NOT NULL DEFAULT '',
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL,
    PRIMARY KEY (symbol, source)
);

-- 월별 학습 종목군 (계산 결과라 같은 달을 다시 계산하면 그 달 전체를 교체한다)
CREATE TABLE universe_members (
    month_start  TEXT NOT NULL,     -- 그 달 첫 거래일 (이 날 장 시작 전 정보로만 골랐다)
    symbol       TEXT NOT NULL,
    rank         INTEGER NOT NULL,  -- 1 = 평균 거래대금 1위
    avg_value    INTEGER NOT NULL,  -- 직전 window_days 거래일 평균 거래대금 (원)
    last_close   INTEGER NOT NULL,  -- 직전 거래일 종가 (원)
    PRIMARY KEY (month_start, symbol)
);

-- 일봉 (수정주가). 수정주가는 나중에 바뀔 수 있어 다시 받으면 교체하고 fetched_at 을 갱신한다
CREATE TABLE daily_bars (
    symbol      TEXT NOT NULL,
    date        TEXT NOT NULL,
    open        INTEGER NOT NULL,
    high        INTEGER NOT NULL,
    low         INTEGER NOT NULL,
    close       INTEGER NOT NULL,
    volume      INTEGER NOT NULL,   -- 주
    value       INTEGER NOT NULL,   -- 거래대금 (원)
    adjusted    INTEGER NOT NULL,   -- 1 = 수정주가
    fetched_at  INTEGER NOT NULL,
    PRIMARY KEY (symbol, date)
) WITHOUT ROWID;
CREATE INDEX daily_bars_date ON daily_bars (date);

-- 1분봉 (정규장 09:00~15:30, 봉 시작 시각 기준). 행 수가 많아(종목 300 × 381 × 250일 ≈ 3천만) 컬럼을 줄였다
-- 받은 시각은 collect_log 에 종목·날짜 단위로 남긴다
CREATE TABLE minute_bars (
    symbol      TEXT NOT NULL,
    ts          INTEGER NOT NULL,   -- 봉 시작 시각 (epoch ns, KST 에서 변환)
    date        TEXT NOT NULL,      -- ts 의 KST 날짜 (날짜별 조회용)
    open        INTEGER NOT NULL,
    high        INTEGER NOT NULL,
    low         INTEGER NOT NULL,
    close       INTEGER NOT NULL,
    volume      INTEGER NOT NULL,   -- 그 1분 체결량 (주)
    acml_value  INTEGER NOT NULL,   -- 그날 그 분까지 누적 거래대금 (원)
    PRIMARY KEY (symbol, ts)
) WITHOUT ROWID;
CREATE INDEX minute_bars_date ON minute_bars (date, symbol);

-- 수집 결과 기록. 이어 받기(이미 받은 것 건너뛰기)와 빈 결과 다시 묻지 않기에 쓴다
-- dataset = minute: date 는 그 분봉 날짜, dataset = daily: date 는 요청 기간의 끝 날짜
CREATE TABLE collect_log (
    dataset     TEXT NOT NULL CHECK (dataset IN ('minute', 'daily')),
    symbol      TEXT NOT NULL,
    date        TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('ok', 'empty', 'error')),
    rows        INTEGER NOT NULL DEFAULT 0,
    message     TEXT NOT NULL DEFAULT '',
    checked_at  INTEGER NOT NULL,
    PRIMARY KEY (dataset, symbol, date)
);
CREATE INDEX collect_log_date ON collect_log (dataset, date);
"""

# ----- 2: 학습 모듈 테이블 -----

_TRAIN_V2 = """
-- 학습 실행 기록. 방식 비교(kind=compare)와 최종 시험(kind=holdout)을 한 행씩 남긴다
-- n_configs_tested: 이 실행까지 시험한 (설정, 방식) 조합 수. 많이 시험할수록 결과를 보수적으로 본다
CREATE TABLE train_runs (
    run_id            TEXT PRIMARY KEY,
    created_at        INTEGER NOT NULL,
    kind              TEXT NOT NULL CHECK (kind IN ('compare', 'holdout')),
    mode              TEXT NOT NULL CHECK (mode IN ('A', 'B', 'C')),
    dataset_hash      TEXT NOT NULL,   -- 피처·라벨 설정 해시 (train/dataset.py settings_hash)
    config_json       TEXT NOT NULL,   -- 전략·학습 설정 전체 (JSON)
    data_start        TEXT NOT NULL,   -- 시험 구간 첫날
    data_end          TEXT NOT NULL,   -- 시험 구간 끝날
    n_folds           INTEGER NOT NULL,
    n_configs_tested  INTEGER NOT NULL,
    metrics_json      TEXT NOT NULL,   -- 성과 지표 (train/metrics.py performance + AUC 등)
    model_path        TEXT NOT NULL DEFAULT '',   -- 마지막 분할(또는 최종) 모델 파일, 학습 폴더 기준 상대 경로
    note              TEXT NOT NULL DEFAULT ''
);

-- 백테스트 거래 (통계 모듈이 읽는다). 시각은 진입·청산 분봉 시작 시각
CREATE TABLE backtest_trades (
    run_id       TEXT NOT NULL REFERENCES train_runs (run_id),
    fold         INTEGER NOT NULL,
    symbol       TEXT NOT NULL,
    date         TEXT NOT NULL,
    entry_ts     INTEGER NOT NULL,
    exit_ts      INTEGER NOT NULL,
    entry_price  INTEGER NOT NULL,   -- 체결가 (원, 슬리피지 반영)
    exit_price   INTEGER NOT NULL,
    qty          INTEGER NOT NULL,
    net_pnl      INTEGER NOT NULL,   -- 수수료·거래세 차감 (원)
    net_ret      REAL NOT NULL,
    exit_reason  TEXT NOT NULL,
    exp_ret      REAL NOT NULL,      -- 진입 때 모델 기대 순수익률
    PRIMARY KEY (run_id, symbol, entry_ts)
);
CREATE INDEX backtest_trades_date ON backtest_trades (run_id, date);
"""

# ----- 3: 수집 모듈 테이블 (지수 일봉, 투자자 매매동향, 2026-12-10) -----

_COLLECT_V3 = """
-- 지수 일봉 (KIS 업종기간별시세 FHKUP03500100). 지수는 소수 둘째 자리까지라 0.01포인트 정수로 둔다
-- D일 값은 장 마감 뒤 확정된다. 학습에서 D일 장중 판단에는 D-1일까지만 쓴다
CREATE TABLE index_daily_bars (
    index_code  TEXT NOT NULL,      -- KIS 업종코드 (0001 KOSPI, 1001 KOSDAQ, 2001 KOSPI200)
    date        TEXT NOT NULL,
    open        INTEGER NOT NULL,   -- 0.01포인트 (5260.88 → 526088)
    high        INTEGER NOT NULL,
    low         INTEGER NOT NULL,
    close       INTEGER NOT NULL,
    volume      INTEGER NOT NULL,   -- 주 (KIS 천주 단위를 바꿔 넣는다)
    value       INTEGER NOT NULL,   -- 원 (KIS 백만원 단위를 바꿔 넣는다)
    fetched_at  INTEGER NOT NULL,
    PRIMARY KEY (index_code, date)
) WITHOUT ROWID;

-- 종목별 투자자 매매동향 일별 (KIS FHPTJ04160001). 순매수 = 매수 - 매도
-- D일 값은 장 마감 뒤(잠정치는 그 뒤에도 바뀔 수 있다) 확정된다. 학습에서 D일 장중 판단에는 D-1일까지만 쓴다
CREATE TABLE investor_daily (
    symbol      TEXT NOT NULL,
    date        TEXT NOT NULL,
    frgn_qty    INTEGER NOT NULL,   -- 외국인 순매수 수량 (주)
    orgn_qty    INTEGER NOT NULL,   -- 기관계 순매수 수량 (주)
    prsn_qty    INTEGER NOT NULL,   -- 개인 순매수 수량 (주)
    frgn_value  INTEGER NOT NULL,   -- 외국인 순매수 대금 (원, KIS 백만원 단위를 바꿔 넣는다)
    orgn_value  INTEGER NOT NULL,
    prsn_value  INTEGER NOT NULL,
    extra_json  TEXT NOT NULL,      -- 그 밖의 투자자(투신·연기금·사모·은행·보험 등) 순매수 필드 (JSON, KIS 단위 그대로)
    fetched_at  INTEGER NOT NULL,
    PRIMARY KEY (symbol, date)
) WITHOUT ROWID;
CREATE INDEX investor_daily_date ON investor_daily (date);

-- collect_log 의 dataset 에 새 종류를 더한다. SQLite 는 CHECK 를 고칠 수 없어 새 테이블로 옮긴다 (행은 그대로)
CREATE TABLE collect_log_v3 (
    dataset     TEXT NOT NULL CHECK (dataset IN ('minute', 'daily', 'index_daily', 'investor')),
    symbol      TEXT NOT NULL,
    date        TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('ok', 'empty', 'error')),
    rows        INTEGER NOT NULL DEFAULT 0,
    message     TEXT NOT NULL DEFAULT '',
    checked_at  INTEGER NOT NULL,
    PRIMARY KEY (dataset, symbol, date)
);
INSERT INTO collect_log_v3 (dataset, symbol, date, status, rows, message, checked_at)
    SELECT dataset, symbol, date, status, rows, message, checked_at FROM collect_log;
DROP TABLE collect_log;
ALTER TABLE collect_log_v3 RENAME TO collect_log;
CREATE INDEX collect_log_date ON collect_log (dataset, date);
"""

# 버전 순서대로. 학습·거래·통계 모듈을 만들 때 여기에 단계를 덧붙인다
MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "collect", "종목 마스터, 수집 대상, 월별 종목군, 일봉, 분봉, 수집 기록", _COLLECT_V1),
    Migration(2, "train", "학습 실행 기록, 백테스트 거래", _TRAIN_V2),
    Migration(3, "collect", "지수 일봉, 종목별 투자자 매매동향, 수집 기록 종류 추가", _COLLECT_V3),
)
