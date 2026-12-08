"""scripts/collect.py 를 처음부터 끝까지: master → daily → universe → minute → status·targets·catalog.

가짜 KIS 와 임시 데이터 루트(conftest 가 MPP_DATA_ROOT 를 바꾼다)의 DB 파일로 돌린다.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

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
        assert set(store.targets.active_symbols()) == {"069500", "005930", "000660", "005935", "00088K", "0120G0"}
        # 분봉이 있는 3종목만 저장, 나머지는 empty 로 기록
        assert store.minute_bars.saved_symbols(DAY) == {"005930", "000660", "069500"}
        assert store.collect_log.count({"dataset": "minute", "status": "empty"}) == 3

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
