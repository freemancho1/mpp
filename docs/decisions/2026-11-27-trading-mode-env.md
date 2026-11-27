#### 2026-11-27 실전/모의 모드를 .env 의 TRADING_MODE 로 받는다

##### 무엇을

- 실전/모의 전환을 `config/trading_mode.yaml` 의 `mode` 대신 저장소 루트 `.env` 의 `TRADING_MODE` 로 읽는다
  - 값: `PAPER` | `LIVE` (대소문자 무시). 없거나 비어 있으면 `PAPER`
  - 그 밖의 값은 실전으로도 모의로도 해석하지 않고 `ConfigError`
  - 비어 있지 않은 환경변수 `TRADING_MODE` 가 `.env` 보다 먼저다 (KIS 키를 읽는 순서와 같다)
- `config/trading_mode.yaml` 은 지웠다. 모드를 정하는 곳을 하나로 두려는 것이다
- `read_env_file` 은 `common/config.py` 로 옮겼다. `mps.kis.rest` 에서도 그대로 import 할 수 있다

##### 왜

- 사용자 요청: 모드를 `.env` 에 `TRADING_MODE=PAPER` 로 정해 두었다
- `.env` 는 Git 에 올리지 않는다. 그래서 저장소마다(mpp, mppx) 사람이 따로 정하고, 커밋으로 실전이 켜지는 일이 없다
- KIS 키·계좌와 같은 파일에 있어, 어느 계좌로 어느 서버에 붙는지를 한곳에서 본다

##### 지키는 규칙 (CLAUDE.md 8절)

- 기본값은 모의다. 실전은 사람이 `.env` 에 `LIVE` 라고 직접 써야만 켜진다
- 코드는 이 값을 쓰거나 바꾸지 않는다. 수집 명령은 지금처럼 `paper` 가 아니면 멈춘다
- 테스트는 실제 `.env` 와 셸의 `TRADING_MODE` 를 쓰지 않는다 (`conftest.py` 의 `_isolate_trading_mode`)

##### 대안

- `trading_mode.yaml` 유지: Git 으로 이력이 남는다는 장점이 있다. 하지만 저장소를 내려받으면 같은 값이 따라오고, `.env` 와 이중 관리가 된다
- 둘 다 읽고 `.env` 우선: 어느 쪽이 적용됐는지 헷갈리기 쉬워 택하지 않았다
