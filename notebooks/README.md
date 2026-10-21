#### 단계별 확인 노트북

- 지금까지 만든 소스코드를 데이터가 흐르는 순서대로 하나씩 실행해 보는 노트북이다
- 각 노트북은 설명(마크다운) → 코드 실행 → 마지막 셀에서 그 단계의 단위 테스트(`pytest`) 순서로 되어 있다
- 연구·확인용이다. 운영 코드는 `src/mps/` 에 있고, 노트북은 그것을 불러서 쓰기만 한다

##### 실행 방법

- VS Code: 노트북을 열고 커널을 `Python (ai_dev)` 로 고른 뒤 위에서부터 셀을 차례로 실행한다
- Jupyter: `conda run -n ai_dev jupyter lab` 을 저장소 루트에서 실행하고 `notebooks/` 를 연다
- 첫 셀이 저장소 루트를 찾아 `src/` 를 import 경로에 넣는다. 패키지 설치는 필요 없다
- 2~9번은 가상 데이터 `synthetic/swing-s7` 를, 6·8·9번은 학습 버전 `intraday-v2` 도 읽는다. 없으면 먼저 만든다
  - `conda run -n ai_dev python scripts/train.py --variant swing-s7 --version intraday-v2`
  - `conda run -n ai_dev python scripts/backtest.py --variant swing-s7 --version intraday-v2`
  - 청산 규칙·라벨 코드를 바꾸면 새 버전 이름으로 다시 학습하고 노트북의 `VERSION` 을 바꾼다

##### 순서

- `1_common_config_time_costs.ipynb`: 설정, KST 시각, 거래 캘린더, 호가단위, 거래비용
- `2_collect_schema_storage_synthetic.ipynb`: 체결·호가 스키마, 추가 전용 저장소, 가상 데이터 생성기
- `3_features_bars_and_features.ipynb`: 1분봉 집계, 인과적 피처, 미래 정보 누출 직접 확인
- `4_setups_and_labels.ipynb`: 셋업(진입 후보), 비용 후 라벨, 이벤트 데이터셋
- `5_exit_rules.ipynb`: 청산 규칙 `ExitPlan` (초기 손절·추적·본전·조임)
- `6_meta_model_and_validation.ipynb`: 메타 모델, 워크포워드·purge/embargo, 진입 승인
- `7_orders_risk_broker_ledger.ipynb`: 주문 상태 머신, 리스크 한도·긴급 정지, 모의 브로커, 원장
- `8_backtest.ipynb`: 비용 반영 백테스트, 지표, 비용 영향
- `9_realtime_engine.ipynb`: 실시간 엔진 리플레이, 실시간=배치 확인, 긴급 정지, 여러 날 실행 (몇 분 걸림)
- `10_pipeline_end_to_end.ipynb`: `scripts/` 로 생성 → 학습 → 백테스트 → 리플레이 전체 실행

##### 쓰기 범위

- 1~9번은 데이터 루트에 쓰지 않는다. 임시 폴더와 메모리 DB 만 쓰고 끝에 지운다
- 10번은 데이터 루트 `synthetic/nb10-<시각>/` 아래에 결과를 쓴다. `USE_TEMP_ROOT = True` 로 바꾸면 임시 폴더에만 쓴다

##### 노트북을 만들며 발견하고 고친 점 (2026-10-21)

- 5번: `scan_bars` 와 분봉 반복 판정이 동점(추적 손절가 = 본전)일 때 청산 사유 이름만 달랐다 → 우선순위로 통일
- 8번: 본전(`breakeven`) 청산이 매도 슬리피지 1틱 때문에 항상 소폭 손실이었다 → 본전에 슬리피지 포함
- 9번: 여러 날 리플레이에서 둘째 날 이후 거래 손익에 이전 날 실현손익이 더해졌다 → 엔진 손익 기준점 수정
- 자세한 내용과 재검증 결과: `docs/decisions/2026-10-21-exit-and-engine-fixes.md`
