#### 집 PC(Windows 11 + WSL2)에서 주말 분봉 백필하기

> 2026-12-10 작성. 결정 기록: `docs/decisions/2026-12-10-home-backfill-merge.md`
> 회사 PC 는 장 마감 뒤 이동이 잦아 분봉 백필이 자주 끊긴다. 과거 1년(필요하면 N년) 백필만 주말에 집 PC 에서 하고, 매일 이어 받기는 회사 PC cron 이 계속 맡는다

---

#### 1. 전체 흐름

- 금요일 (회사 PC): 수집을 멈추고 DB 사본을 USB 로 가져간다 (`collect.py export`)
- 주말 (집 PC): 그 사본으로 분봉을 이어 받는다 (`collect.py minute --keep-going --stop-on-blackout`)
- 일요일 밤 (집 PC): 멈추고 DB 사본을 USB 로 가져온다 (`collect.py export`)
- 월요일 15:45 전 (회사 PC): 집 PC 의 사본을 합친다 (`collect.py merge`)
- 백필이 다 끝나면 집 PC 는 더 쓰지 않는다
- **같은 APP KEY 로 두 PC 가 동시에 KIS 를 부르면 안 된다.** 잠금 파일은 PC 마다 따로라 두 PC 사이에서는 막아 주지 못한다. 위 순서를 지키는 것이 유일한 장치다

---

#### 2. 집 PC 처음 준비 (한 번만)

##### 2.1 `wsl --install` 다음

- PowerShell(관리자)에서 `wsl --install` 을 마쳤으면 **Windows 를 재부팅**한다
- 재부팅하면 Ubuntu 창이 저절로 열린다. 안 열리면 시작 메뉴에서 `Ubuntu` 를 연다
  - 리눅스 사용자 이름과 비밀번호를 만든다 (Windows 계정과 달라도 된다. 비밀번호는 `sudo` 에 쓴다)
- PowerShell 에서 WSL 2 로 도는지 확인한다

```powershell
wsl -l -v          # Ubuntu 의 VERSION 이 2 여야 한다
```

- 1 이면 `wsl --set-version Ubuntu 2`
- 이후 Ubuntu 작업은 **Windows 터미널**(시작 메뉴 "터미널")의 Ubuntu 탭에서 한다. 아래 명령은 모두 Ubuntu 안에서 친다

##### 2.2 Ubuntu 기본 패키지

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl sqlite3
```

##### 2.3 Windows 절전 끄기

- 설정 → 시스템 → 전원 → "화면 및 절전": 전원 연결 시 **절전 모드 "안 함"** (화면 끄기는 켜도 된다)
- PC 가 잠들면 WSL 도 멈춘다. 수집은 이어 받기가 되므로 데이터가 깨지지는 않지만 그동안 진행이 없다

##### 2.4 코드 받기 (둘 중 하나)

- 저장소는 반드시 WSL 홈(`~/projects/mpp`)에 둔다. Windows 드라이브(`/mnt/c/...`) 위에서는 SQLite 가 느리고 파일 잠금을 믿을 수 없다
- **방법 1: GitHub** (회사 PC 에서 `git push` 를 해 둔 경우)

```bash
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/freemancho1/mpp.git
# 비공개 저장소면 비밀번호 대신 GitHub Personal Access Token 을 넣는다
```

- **방법 2: USB 로 git bundle** (push 하지 않을 때)
  - 회사 PC: `git -C ~/projects/mpp bundle create /media/$USER/<USB이름>/mpp.bundle main`
  - 집 PC: USB 가 Windows 에서 `D:` 이면 WSL 에서는 `/mnt/d` 다

```bash
mkdir -p ~/projects && cd ~/projects
git clone /mnt/d/mpp.bundle mpp
```

- 나중에 코드가 바뀌면: 방법 1은 `git -C ~/projects/mpp pull`, 방법 2는 새 bundle 을 만들어 `git -C ~/projects/mpp pull /mnt/d/mpp.bundle main`

##### 2.5 환경 만들기

```bash
cd ~/projects/mpp
bash scripts/wsl_setup.sh
```

- Miniforge(conda) 설치 → `ai_dev` 환경(회사 PC 와 같은 버전) → 데이터 루트(`~/projects/datas/mpp`) → `.env` 확인 → 테스트까지 한다
- 끝에 `... passed` 가 나오면 된다. 처음 설치했다면 터미널을 닫았다 다시 연다 (`conda` 명령이 잡히게)

##### 2.6 `.env` 만들기

- 회사 PC 의 `.env` 와 같은 내용으로 직접 만든다. 키를 메신저·메일·클라우드 드라이브로 보내지 않는다

```bash
nano ~/projects/mpp/.env       # 회사 PC .env 를 보며 입력, Ctrl+O 저장, Ctrl+X 나가기
chmod 600 ~/projects/mpp/.env
```

- 들어갈 이름은 `wsl_setup.sh` 가 `.env` 가 없을 때 보여 준다 (`QUOTE_SERVER`, `KIS_QUOTE_APP_KEY` 등)

##### 2.7 별칭 (선택)

- 명령이 길어 `~/.bashrc` 끝에 별칭을 둔다

```bash
echo 'alias mpc="conda run --no-capture-output -n ai_dev python ~/projects/mpp/scripts/collect.py"' >> ~/.bashrc
source ~/.bashrc
mpc --help
```

- 아래에서는 `mpc` 로 줄여 쓴다. 회사 PC 에서는 원래 명령(`conda run -n ai_dev python scripts/collect.py ...`)을 쓴다

##### 2.8 Claude Code 설치와 사용 (선택)

- 집 PC 에서 막히면 Claude Code 의 도움을 받는다. **WSL Ubuntu 안에** 설치한다 (Windows 쪽이 아니라 저장소가 있는 곳)
- 설치 (공식 설치 스크립트. 방법이 바뀌었을 수 있으니 막히면 https://docs.claude.com/en/docs/claude-code/setup 을 본다)

```bash
curl -fsSL https://claude.ai/install.sh | bash
# 설치 뒤 터미널을 다시 열거나 source ~/.bashrc
claude --version
claude doctor          # 설치 상태 점검
```

- 처음 실행과 로그인

```bash
cd ~/projects/mpp      # 반드시 저장소 루트에서 실행한다 (CLAUDE.md 를 읽어 이 저장소 규칙을 따른다)
claude
```

  - 처음 실행하면 로그인 방법을 묻는다. 회사 PC 와 같은 Claude 계정으로 로그인한다
  - WSL 에서 브라우저가 자동으로 열리지 않으면, 화면에 나온 주소를 Windows 브라우저에 붙여 넣고 로그인한 뒤 받은 코드를 터미널에 넣는다
  - 처음 폴더를 열 때 "이 폴더를 믿느냐"를 물으면 저장소 폴더가 맞는지 보고 허용한다
- 알아 둘 점
  - 회사 PC 의 Claude 대화 기록과 메모리는 집 PC 로 넘어오지 않는다. 대신 저장소의 `CLAUDE.md`, 이 안내문, `docs/decisions/` 를 읽고 맥락을 잡는다
  - 첫 요청에 "지금 집 PC(WSL)에서 docs/guides/wsl-home-backfill.md 대로 주말 백필 중이다" 라고 밝혀 두면 회사 PC 로 착각하지 않는다
  - `CLAUDE.md` 규칙대로 Claude 는 `.env` 를 읽거나 쓰지 않는다. `.env` 는 2.6절대로 직접 만든다
  - Claude 가 KIS 를 부르는 명령(`minute`, `catalog probe` 등)을 실행하려 하면, 회사 PC 수집이 멈춰 있는지 먼저 확인하고 허락한다
  - 수집이 도는 터미널(4.2절)과 Claude 터미널은 따로 연다. Windows 터미널에서 탭을 하나 더 열면 된다
- 이렇게 물어보면 된다
  - "wsl_setup.sh 가 실패했어. 출력 보고 고쳐 줘"
  - "collect.py status 결과를 보고 백필이 얼마나 남았는지 알려 줘"
  - "수집 로그(~/projects/datas/mpp/logs/collect.log)에 오류가 반복되는데 원인을 봐 줘"
  - "일요일 밤이야. 5절대로 멈추고 export 하는 순서를 같이 해 줘"
- 집 PC 에서 코드를 고쳤다면 커밋만 하고, push 와 회사 PC 반영은 회사 PC 에서 확인한 뒤에 한다 (두 PC 의 코드·DB 스키마가 어긋나지 않게)

---

#### 3. 금요일 (회사 PC): 멈추고 사본 가져가기

- 15:45 cron `routine` 이 시작한 분봉 수집(`--keep-going`)은 다 받을 때까지 주말에도 돈다. 집 PC 와 겹치지 않게 **먼저 멈춘다**

```bash
pgrep -af collect.py                 # 도는 수집 프로세스 확인
pkill -f "scripts/collect.py"        # 멈춘다 (받던 종목·날짜 하나만 버리고, 다음에 그것부터 다시 받는다)
pgrep -af collect.py                 # 아무것도 안 나오면 된다
```

- 사본을 USB 로 만든다 (파일 하나, 410MB 기준 몇 초)

```bash
cd ~/projects/mpp
conda run -n ai_dev python scripts/collect.py export /media/$USER/<USB이름>/mpp-work-$(date +%Y%m%d).sqlite3
```

- 회사 PC 를 주말에 켜 둘 거라면, 재부팅하지 않게 한다 (cron 의 `@reboot` 가 `routine` 을 다시 띄운다). 끄고 가면 상관없다

---

#### 4. 주말 (집 PC): 백필

##### 4.1 사본 넣기

```bash
DB=~/projects/datas/mpp/db/mpp.sqlite3
# 지난주에 쓰던 DB 가 있으면 치워 둔다 (그 내용은 월요일에 이미 회사 PC 로 합쳤다)
[ -f $DB ] && mv $DB $DB.old-$(date +%Y%m%d) && rm -f $DB-wal $DB-shm
cp /mnt/d/mpp-work-YYYYMMDD.sqlite3 $DB
mpc status                           # 회사 PC 의 status 와 같으면 된다
mpc minute --dry-run                 # 남은 종목·날짜와 예상 시간 (KIS 를 부르지 않는다)
```

##### 4.2 시작

```bash
mpc minute --keep-going --stop-on-blackout 2>&1 | tee -a ~/projects/datas/mpp/logs/collect_minute.out
```

- **이 터미널 창을 닫지 않는다.** 창을 닫으면 WSL 이 프로세스를 끝낼 수 있다
- `--keep-going`: 집 인터넷이 끊기면 10분 뒤 스스로 다시 시작한다
- `--stop-on-blackout`: 월요일 08:30 이 되면 스스로 끝낸다. 15:40 에 다시 돌아 회사 PC 의 15:45 `routine` 과 겹치는 일을 막는다
- 마스터·일봉·종목군은 금요일 사본에 이미 있으니 집에서는 `minute` 만 돌린다

##### 4.3 진행 확인 (다른 탭에서)

```bash
mpc status                                        # 분봉 날짜 수, 수집 기록 ok/empty/error
tail -f ~/projects/datas/mpp/logs/collect.log     # 진행 로그 (Ctrl+C 로 보기만 멈춤)
```

---

#### 5. 일요일 밤 (집 PC): 멈추고 사본 가져오기

- 수집 창에서 `Ctrl+C` 로 멈춘다 (받던 종목·날짜 하나만 버린다)
- 사본을 USB 로 만든다

```bash
mpc export /mnt/d/mpp-home-$(date +%Y%m%d).sqlite3
```

- 아직 다 못 받았으면 다음 주말에 3절부터 다시 한다. 회사 PC 가 합친 최신 DB 를 다시 가져오므로 받은 것을 또 받지 않는다

---

#### 6. 월요일 15:45 전 (회사 PC): 합치기

- 회사 PC 를 켜면 cron 의 `@reboot` 가 `routine` 을 띄운다. 장중에는 분봉 단계가 15:40 까지 잠금을 쥔 채 기다리므로 `merge` 가 "건너뜀" 으로 끝난다
  - 그 `routine` 을 멈추고 합친다. 15:45 cron 이 다시 `routine` 을 부르므로 빠지는 것은 없다

```bash
cd ~/projects/mpp
pkill -f "scripts/collect.py"; pgrep -af collect.py        # 아무것도 안 나와야 한다
cp /media/$USER/<USB이름>/mpp-home-YYYYMMDD.sqlite3 ~/mpp-home.sqlite3
conda run -n ai_dev python scripts/collect.py merge ~/mpp-home.sqlite3 --dry-run   # 들어올 양만 센다
conda run -n ai_dev python scripts/collect.py merge ~/mpp-home.sqlite3
conda run -n ai_dev python scripts/collect.py universe
conda run -n ai_dev python scripts/collect.py status
```

- 합치는 규칙
  - 분봉: 이미 있는 봉은 그대로, 없는 봉만 추가 (지우지 않는다)
  - 일봉·종목 마스터·지수 일봉·투자자 매매동향: 나중에 받은 쪽
  - 수집 기록: ok > empty > error, 같으면 나중 기록
  - 수집 대상·월별 종목군·학습 기록은 합치지 않는다 (`universe` 로 다시 계산)
- 여러 번 합쳐도 결과가 같다. 실수로 두 번 돌려도 괜찮다
- `status` 의 분봉 날짜 수가 늘었으면 `~/mpp-home.sqlite3` 와 USB 의 사본을 지운다

---

#### 7. 문제 해결

- `다른 수집이 KIS 를 쓰고 있어 merge 를 건너뜀`: 같은 PC 에 수집 프로세스가 돌고 있다. `pgrep -af collect.py` 로 확인하고 멈춘 뒤 다시 한다
- `붙인 DB 의 스키마 버전(n)을 이 코드가 다룰 수 없습니다`: 두 PC 의 코드 버전이 다르다. 집 PC 코드를 회사 PC 와 맞춘다 (2.4절)
- `DB 스키마 버전(n)이 코드(m)보다 높습니다`: 회사 PC 사본이 새 코드로 만든 DB 다. 집 PC 에서 `git pull` 로 코드를 맞춘다 (2026-12-10 스키마 3단계)
- 집 PC 에서는 `minute` 만 돌린다. 지수 일봉·투자자 매매동향은 호출이 적어 회사 PC `routine` 이 받는다
- `이미 있는 파일에는 쓰지 않습니다`: `export` 는 덮어쓰지 않는다. 다른 파일 이름을 쓴다
- KIS 토큰 오류가 이어질 때: 토큰은 PC 마다 `~/.cache/mpp/kis/` 에 따로 받는다. 1분에 한 번만 발급되므로 잠시 뒤 다시 시작한다
- 집 PC 에서 `catalog probe` 처럼 KIS 를 부르는 다른 명령도 회사 PC 가 멈춰 있을 때만 쓴다
