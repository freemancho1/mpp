"""scripts/collect.py 를 처음부터 끝까지: master → daily → universe → minute → status·targets·catalog.

가짜 KIS 와 임시 데이터 루트(conftest 가 MPP_DATA_ROOT 를 바꾼다)의 DB 파일로 돌린다.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from mps.common.config import load_paths
from mps.common.timeutil import kst
from mps.kis import master as kis_master
from mps.store import open_store
from tests.kis_fake import FakeKis, daily_row, fixture_minute_rows, make_client
from tests.test_kis_master import master_zip

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect.py"
DAY = dt.date(2026, 10, 20)


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("collect_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """가짜 KIS 에 붙은 main. 마스터 다운로드도 fixture zip 으로 바꾼다."""
    monkeypatch.setattr(kis_master, "download_master", lambda url, http=None: master_zip())
    fake = FakeKis()
    # 2026-07-01 ~ 10-30 평일 일봉 (월별 종목군의 min_history_days 60 을 넘기게)
    days = [dt.date(2026, 7, 1) + dt.timedelta(days=i) for i in range(122)]
    days = [day for day in days if day.weekday() < 5]
    values = {"005930": 9_000, "000660": 8_000, "005935": 1_000, "00088K": 500, "0120G0": 700, "069500": 5_000}
    for symbol, value in values.items():
        fake.daily[symbol] = [daily_row(day, 50_000, value) for day in days]
    for symbol in ("005930", "000660", "069500"):
        fake.minute[(symbol, DAY)] = fixture_minute_rows(DAY)
    script = load_script()

    def run(*argv: str) -> int:
        return script.main(list(argv), make_client=lambda: make_client(tmp_path, fake))
    run.fake = fake  # type: ignore[attr-defined]
    run.script = script  # type: ignore[attr-defined]
    return run


def test_full_flow(cli, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli("master") == 0
    assert cli("daily", "--start", "2026-07-01", "--end", "2026-10-30") == 0
    # 같은 기간으로 다시 돌리면 받을 것이 없다
    calls = cli.fake.count("daily")
    assert cli("daily", "--start", "2026-07-01", "--end", "2026-10-30") == 0
    assert cli.fake.count("daily") == calls

    assert cli("universe", "--start", "2026-10-01", "--end", "2026-10-31") == 0
    capsys.readouterr()
    assert cli("minute", "--start", "2026-10-20", "--end", "2026-10-20", "--dry-run") == 0
    assert cli.fake.count("minute") == 0          # --dry-run 은 KIS 분봉을 부르지 않는다
    assert "시세 서버: paper (조회 전용" in capsys.readouterr().out   # .env 가 없으면 모의 서버
    assert cli("minute", "--start", "2026-10-20", "--end", "2026-10-20", "--ignore-blackout") == 0

    with open_store() as store:
        # 종목군: 일봉이 있는 ST 5종목 중 상위 (top_n 200 이라 모두), 맥락 069500
        assert store.targets.active_symbols()[0] == "069500"
        assert set(store.targets.active_symbols()) == {"069500", "229200", "005930", "000660", "005935", "00088K",
                                                       "0120G0"}
        # 분봉이 있는 3종목만 저장, 나머지는 empty 로 기록
        assert store.minute_bars.saved_symbols(DAY) == {"005930", "000660", "069500"}
        assert store.collect_log.count({"dataset": "minute", "status": "empty"}) == 4   # 229200 포함

    capsys.readouterr()
    assert cli("status") == 0
    out = capsys.readouterr().out
    assert "종목 마스터: 7종목" in out and "분봉: 1일" in out


def test_targets_and_catalog(cli, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli("master") == 0
    assert cli("catalog", "groups") == 0
    assert "EF ETF" in capsys.readouterr().out
    assert cli("targets", "add", "069500", "--note", "KODEX 200") == 0
    assert cli("catalog", "search", "KODEX") == 0
    assert "[대상: manual]" in capsys.readouterr().out
    assert cli("targets", "disable", "069500") == 0
    assert cli("targets", "list") == 0
    assert "0건" in capsys.readouterr().out
    assert cli("targets", "list", "--all") == 0
    assert "(꺼짐)" in capsys.readouterr().out
    assert cli("targets", "add", "bad!") == 1
    assert cli("catalog", "probe", "069500", "--day", "2026-10-20") == 0
    assert "분봉 2026-10-20: 381개" in capsys.readouterr().out
    with open_store() as store:
        assert store.minute_bars.count() == 0    # probe 는 저장하지 않는다


def test_routine_runs_all_steps_and_resumes(cli, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture[str]) -> None:
    # 장 마감 뒤 시각으로 고정 (blackout 밖이라 분봉까지 받는다)
    monkeypatch.setattr(cli.script, "now_kst", lambda: kst(dt.date(2026, 10, 30), dt.time(16, 0)))
    assert cli("routine") == 0
    assert "routine 끝: 실패 없음" in capsys.readouterr().out
    with open_store() as store:
        assert store.instruments.count() == 7
        assert "005930" in store.targets.active_symbols()
        assert store.minute_bars.saved_symbols(DAY) == {"005930", "000660", "069500"}
    # 다음 날 다시 돌려도 이미 받은 종목·날짜의 분봉은 다시 묻지 않는다
    minute_calls = cli.fake.count("minute")
    monkeypatch.setattr(cli.script, "now_kst", lambda: kst(dt.date(2026, 10, 31), dt.time(16, 0)))
    assert cli("routine") == 0
    with open_store() as store:
        assert store.minute_bars.saved_symbols(DAY) == {"005930", "000660", "069500"}
    new_days_only = cli.fake.count("minute") - minute_calls
    assert new_days_only < minute_calls


def test_routine_collects_index_and_investor(cli, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    from tests.kis_fake import index_row, investor_row

    days = [dt.date(2026, 10, 1) + dt.timedelta(days=i) for i in range(30)]
    days = [day for day in days if day.weekday() < 5]
    cli.fake.index_daily["0001"] = [index_row(day) for day in days]
    cli.fake.investor["005930"] = [investor_row(day) for day in days]
    # 금요일 장 마감 뒤: 투자자는 당일(잠정치)을 빼고 목요일까지
    monkeypatch.setattr(cli.script, "now_kst", lambda: kst(dt.date(2026, 10, 30), dt.time(16, 0)))
    assert cli("routine") == 0
    with open_store() as store:
        assert store.index_daily_bars.read_frame(["0001"])["date"].max() == dt.date(2026, 10, 30)
        investor = store.investor_daily.read_frame(["005930"])
        assert investor["date"].max() == dt.date(2026, 10, 29)
        # 수집 대상에 없는 종목은 받지 않는다
        assert set(store.investor_daily.read_frame()["symbol"]) == {"005930"}
    capsys.readouterr()
    assert cli("status") == 0
    out = capsys.readouterr().out
    assert "지수 일봉 0001:" in out and "투자자 매매동향: 1종목" in out
    # 같은 날 다시 돌리면 지수·투자자는 묻지 않는다
    before = cli.fake.count("index_daily") + cli.fake.count("investor")
    assert cli("index") == 0 and cli("investor") == 0
    assert cli.fake.count("index_daily") + cli.fake.count("investor") == before


def test_routine_skips_universe_when_daily_fails(cli, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli.script, "now_kst", lambda: kst(dt.date(2026, 10, 30), dt.time(16, 0)))
    monkeypatch.setattr(cli.script, "cmd_daily", lambda args, store, make_client: 1)
    called: list[str] = []
    monkeypatch.setattr(cli.script, "cmd_universe", lambda args, store, make_client: called.append("u") or 0)
    assert cli("routine") == 1
    assert called == []                     # 반쪽 일봉으로 종목군을 고르지 않는다
    assert "실패 daily" in capsys.readouterr().out


def test_catalog_raw_saves_response_outside_db(cli, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.kis_fake import index_row

    cli.fake.index_daily["0001"] = [index_row(dt.date(2016, 1, 4), "1918.76"), index_row(dt.date(2016, 1, 5))]
    assert cli("catalog", "raw", "index_daily", "--start", "2016-01-01", "--end", "2016-01-31") == 0
    out = capsys.readouterr().out
    assert "output2: 2행, 날짜 20160104~20160105" in out
    assert "bstp_nmix_prpr" in out
    saved = list((load_paths().data_root / "probe").glob("index_daily-0001-*.json"))
    assert len(saved) == 1
    with open_store() as store:
        assert store.instruments.count() == 0     # DB 에는 아무것도 쓰지 않는다


def test_keep_going_stop_on_blackout(cli, monkeypatch: pytest.MonkeyPatch) -> None:
    # 월요일 장중 시각: --keep-going 만이면 기다렸다 다시 돌지만, --stop-on-blackout 이면 바로 끝난다
    monkeypatch.setattr(cli.script, "now_kst", lambda: kst(dt.date(2026, 11, 2), dt.time(9, 0)))
    monkeypatch.setattr(cli.script.time, "sleep", lambda seconds: pytest.fail("기다리면 안 된다"))
    assert cli("master") == 0
    assert cli("minute", "--keep-going", "--stop-on-blackout") == 1
    assert cli.fake.count("minute") == 0


def test_kis_lock_blocks_second_collector(cli, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli("master") == 0
    logs_dir = load_paths().logs_dir
    logs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / cli.script.LOCK_FILE_NAME, "w") as other:
        # 다른 프로세스(예: 띄워 둔 minute --keep-going)가 잠금을 쥐고 있는 상황
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capsys.readouterr()
        assert cli("daily", "--start", "2026-07-01", "--end", "2026-10-30") == 1
        assert cli.fake.count("daily") == 0
        assert cli("routine") == 0           # cron 이 겹친 것은 정상 종료
        assert "건너뜀" in capsys.readouterr().out
        # KIS 를 부르지 않는 명령은 잠금과 관계없이 돈다
        assert cli("status") == 0
        assert cli("minute", "--dry-run", "--start", "2026-10-20", "--end", "2026-10-20") == 0
    assert cli("daily", "--start", "2026-07-01", "--end", "2026-10-30") == 0
    assert cli.fake.count("daily") > 0
