#### 2026-11-25 APP KEY 는 mppx 가 쓴다 (calls_enabled 스위치)

##### 무엇을

- `config/kis.yaml` 에 `calls_enabled` 를 두었다. true 인 저장소만 KIS 클라이언트를 만들 수 있다
  - `KisRestClient` 가 만들어질 때 확인하고, false 면 `KisCallsDisabledError`
  - `scripts/collect.py` 의 수집 명령(master·daily·minute·catalog probe)은 시작할 때 안내를 띄우고 멈춘다
- mpp 는 false, mppx 는 true 로 둔다. mppx 시험이 끝나 mpp 에서 수집을 다시 시작할 때 사람이 바꾼다 (mppx 를 먼저 false 로)
- mppx 코드는 mppx 저장소 루트의 `.env` 를 읽는다 (사용자가 2026-10-23 에 복사해 둠)

##### 왜

- 사용자가 mppx 시험이 끝나기 전에는 mpp 를 돌릴 계획이 없다고 했다
- APP KEY 하나의 호출 한도(초당 약 1회)를 두 저장소가 나눠 쓰면 넘친다. 약속만으로는 실수로 mpp 수집을 띄울 수 있어 코드로 막는다

##### 대안

- mpp 의 `.env` 를 지우거나 비우기: 키 파일은 Claude 가 다루지 않는 규칙이 있고, 다시 쓸 때 번거롭다
- 프로세스 잠금 파일(두 저장소가 함께 보는 파일): 동시 실행은 막지만 "지금은 mppx 만" 이라는 결정을 드러내지 못한다
